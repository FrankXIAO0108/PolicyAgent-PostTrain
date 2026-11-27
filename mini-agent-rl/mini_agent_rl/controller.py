"""Read top-to-bottom: collect -> validate -> lease -> learn -> publish -> checkpoint."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import uuid

from .buffer import GroupBuffer
from .checkpoint import load_checkpoint, restore_rng_state, write_checkpoint
from .contracts import Task, digest
from .environments.arithmetic import ArithmeticEnvironment
from .learner_factory import build_learner
from .observability import Events
from .policies.toy import ToyPolicy
from .rollout import RolloutFailure, RolloutWorker
from .weights import WeightPublisher

SCOPE = "TOY_SCALAR_GRPO_CPU_NOT_LLM_TRAINING"


def source_hashes():
    root = Path(__file__).resolve().parent
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py"))}


def validate_config(config):
    required = {"backend", "seed", "updates", "group_size", "buffer_capacity_groups", "max_steps",
                "max_completion_tokens", "learning_rate", "clip_epsilon", "beta", "initial_logit"}
    if (not required <= set(config) or set(config) - required - {"learner"}
            or config["backend"] != "toy_scalar" or config.get("learner", "analytic") not in ("analytic", "torch")):
        raise ValueError("Use the explicit toy_scalar configuration; LLM adapters are not implemented")
    for key in ("seed", "updates", "group_size", "buffer_capacity_groups", "max_steps", "max_completion_tokens"):
        if type(config[key]) is not int or config[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}")
    if config["group_size"] < 2:
        raise ValueError("GRPO requires group_size >= 2")
    for key in ("learning_rate", "clip_epsilon", "beta", "initial_logit"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]):
            raise ValueError(f"Invalid {key}")
    if config["learning_rate"] <= 0 or not 0 < config["clip_epsilon"] < 1 or config["beta"] < 0:
        raise ValueError("Invalid optimizer parameters")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(config, output: Path, *, resume: Path | None = None, stop_after: int | None = None):
    validate_config(config)
    sources, config_hash = source_hashes(), digest(config)
    saved = load_checkpoint(resume, config_hash, sources) if resume else None
    if saved:
        consumed = saved["buffer"]["committed_samples"]
        if len(set(consumed)) != len(consumed) or len(consumed) != saved["completed_updates"] * config["group_size"]:
            raise ValueError("Checkpoint consumed sample count mismatch")
    start = saved["completed_updates"] if saved else 0
    target = config["updates"] if stop_after is None else stop_after
    if type(target) is not int or not start < target <= config["updates"]:
        raise ValueError("Target must follow the checkpoint and not exceed configured updates")
    if output.exists():
        raise FileExistsError(output)
    learner, learner_runtime = build_learner(config, saved["learner"] if saved else None)
    output.mkdir(parents=True, exist_ok=False)
    run_id = saved["run_id"] if saved else uuid.uuid4().hex
    attempt_id = uuid.uuid4().hex
    events = Events(output / "events.jsonl", run_id=run_id, attempt_id=attempt_id)
    raw = Events(output / "trajectories.jsonl", run_id=run_id, attempt_id=attempt_id)
    metrics = Events(output / "updates.jsonl", run_id=run_id, attempt_id=attempt_id)
    publisher = WeightPublisher(learner.snapshot)
    buffer = GroupBuffer(config["buffer_capacity_groups"], **(saved["buffer"] if saved else {}))
    rng = random.Random(config["seed"])
    if saved:
        rng.setstate(restore_rng_state(saved["rng_state"]))
    manifest = {"schema_version": "mini-agent-rl-run-v1", "scope": SCOPE, "run_id": run_id, "attempt_id": attempt_id,
                "config": config, "config_sha256": config_hash, "sources_sha256": sources,
                "python": sys.version, "command": sys.argv, "backend": "toy_scalar_cpu",
                "learner_runtime": learner_runtime,
                "resume": {"path": str(resume.resolve()),
                           "sha256": hashlib.sha256(resume.read_bytes()).hexdigest()} if resume else None,
                "start_update": start, "target_update": target,
                "paid_api": False, "gpu": False, "llm_training": False}
    write_json(output / "manifest.json", manifest)
    worker = RolloutWorker(ArithmeticEnvironment, events, config["max_steps"], config["max_completion_tokens"])
    last_checkpoint = None
    try:
        for index in range(start, target):
            group_id = f"{run_id}/g{index:06d}"
            task = Task(f"arithmetic-{index}", rng.randrange(2**31), "Look up two numbers, add, then submit.")
            seeds = [rng.randrange(2**31) for _ in range(config["group_size"])]
            events.emit("task_scheduled", group_id=group_id, task=asdict(task),
                        candidate_seeds=seeds, policy_version=publisher.current.version)
            with events.span("rollout_group", group_id=group_id):
                group = worker.collect_group(task, ToyPolicy(publisher.acquire()), group_id, seeds,
                                             on_candidate=lambda row: raw.emit("candidate", **asdict(row)))
            buffer.put(group, group_size=config["group_size"], snapshot=publisher.current)
            leased = buffer.lease(group_id)
            with events.span("learner_update", group_id=group_id):
                update = learner.update(leased)
            publisher.publish(learner.snapshot)
            buffer.ack(group_id)
            metrics.emit("update", update_index=index + 1, group_id=group_id,
                         rewards=[r.reward for r in group.trajectories], **update)
            payload = {"schema_version": "mini-agent-rl-checkpoint-v1", "run_id": run_id,
                       "config_sha256": config_hash, "sources_sha256": sources,
                       "completed_updates": index + 1, "next_group": index + 1,
                       "learner": learner.state_dict(), "buffer": buffer.state_dict(),
                       "rng_state": rng.getstate()}
            last_checkpoint = output / "checkpoints" / f"update-{index + 1:04d}.json"
            with events.span("checkpoint_save", group_id=group_id):
                write_checkpoint(last_checkpoint, payload)
            events.emit("checkpoint_committed", update_index=index + 1,
                        path=str(last_checkpoint), policy_sha256=publisher.current.sha256)
    except Exception as exc:
        details = {"status": "FAILED", "scope": SCOPE, "exception_type": type(exc).__name__,
                   "message": str(exc), "training_eligible": False,
                   "recovery": "Restart from the last complete checkpoint in a NEW output directory"}
        if isinstance(exc, RolloutFailure):
            details.update(sample_id=exc.sample_id, partial_transitions=[asdict(t) for t in exc.transitions])
        write_json(output / "failure.json", details)
        raise
    result = {"status": "COMPLETED" if target == config["updates"] else "STOPPED_AT_CHECKPOINT",
              "scope": SCOPE, "learner_runtime": learner_runtime,
              "completed_updates": target, "new_updates": target - start,
              "new_trajectories": (target - start) * config["group_size"],
              "policy_version": publisher.current.version, "policy_sha256": publisher.current.sha256,
              "logit": publisher.current.state()["logit"], "checkpoint": str(last_checkpoint)}
    write_json(output / "summary.json", result)
    return result

