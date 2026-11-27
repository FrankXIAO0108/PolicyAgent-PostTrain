"""Local causal-LM runner, reusing task/group/buffer/events contracts."""
from dataclasses import asdict
from pathlib import Path
import random
import sys
import time
import uuid

import torch
import transformers

from ..buffer import GroupBuffer
from ..checkpoint import restore_rng_state
from ..contracts import Task, digest
from ..controller import source_hashes, write_json
from ..observability import Events
from . import checkpoint
from .config import authorize_device, validate
from .learner import CausalGRPOLearner
from .model import LocalCausalLM
from .rollout import LMRolloutFailure, LMRolloutWorker


def run(config, output, *, sample_only=False, resume=None, stop_after=None, allow_gpu=False):
    validate(config)
    authorize_device(config, allow_gpu=allow_gpu)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if sample_only and resume:
        raise ValueError("Pure sampling cannot resume an optimizer checkpoint")
    sources, config_hash = source_hashes(), digest(config)
    restored = checkpoint.inspect(resume, config_hash, sources) if resume else None
    start = restored["completed_updates"] if restored else 0
    target = config["updates"] if stop_after is None else stop_after
    if type(target) is not int or not start < target <= config["updates"]:
        raise ValueError("Invalid target group/update boundary")
    output.mkdir(parents=True)
    run_id = restored["run_id"] if restored else uuid.uuid4().hex
    attempt_id = uuid.uuid4().hex
    events = Events(output / "events.jsonl", run_id=run_id, attempt_id=attempt_id)
    raw = Events(output / "trajectories.jsonl", run_id=run_id, attempt_id=attempt_id)
    metrics = Events(output / "updates.jsonl", run_id=run_id, attempt_id=attempt_id)
    gpu = config["device"] != "cpu"
    scope = f"LOCAL_CAUSAL_LM_{'CUDA' if gpu else 'CPU'}_{'SAMPLING' if sample_only else 'GRPO'}"
    rng = random.Random(config["seed"])
    if restored:
        rng.setstate(restore_rng_state(restored["rng_state"]))
    buffer = GroupBuffer(1, **(restored["buffer"] if restored else {}))
    if restored and (len(buffer.committed_groups) != start or
                     len(buffer.committed_samples) != start * config["group_size"]):
        raise ValueError("Checkpoint consumed groups/samples mismatch")
    write_json(output / "manifest.json", {"scope": scope, "config": config, "config_sha256": config_hash,
               "sources_sha256": sources, "run_id": run_id, "attempt_id": attempt_id,
               "torch": torch.__version__, "transformers": transformers.__version__, "python": sys.version,
               "command": sys.argv, "resume": str(resume) if resume else None,
               "gpu": gpu, "paid_api": False, "local_files_only": True, "training": not sample_only})
    last_checkpoint = None
    backend = None
    run_started = time.perf_counter()
    try:
        with events.span("model_load"):
            backend = LocalCausalLM(config, training=not sample_only, allow_gpu=allow_gpu, events=events)
        learner = None if sample_only else CausalGRPOLearner(backend, events)
        if restored:
            checkpoint.restore(resume, restored, backend, learner)
        write_json(output / "model_binding.json", {"input_sha256": backend.input_sha256,
                   "tokenizer_sha256": backend.tokenizer_sha256, "snapshot": asdict(backend.snapshot),
                   "parameters": sum(p.numel() for p in backend.actor.parameters()), "dtype": "float32",
                   "cache_mode": backend.cache_mode, "device": str(backend.device),
                   "cuda_runtime": torch.version.cuda,
                   "gpu_name": torch.cuda.get_device_name(backend.device) if gpu else None,
                   "profile_gpu": config.get("profile_gpu", False)})
        worker = LMRolloutWorker(backend, events)
        workload_started = time.perf_counter()
        for index in range(start, target):
            task = Task(f"arithmetic-{index}", rng.randrange(2**31), "Look up two numbers, add, then submit.")
            seeds = [rng.randrange(2**31) for _ in range(config["group_size"])]
            group_id = f"{run_id}/g{index:06d}"
            events.emit("task_scheduled", task=asdict(task), group_id=group_id, seeds=seeds,
                        policy_version=backend.version)
            with events.span("rollout_group", group_id=group_id):
                group = worker.collect_group(task, group_id, seeds,
                                             on_candidate=lambda row: raw.emit("candidate", **asdict(row)))
            backend.profiler.flush(boundary=f"{group_id}/rollout")
            buffer.put(group, group_size=config["group_size"], snapshot=backend.snapshot)
            leased = buffer.lease(group_id)
            if sample_only:
                buffer.ack(group_id)
                continue
            with events.span("learner_update", group_id=group_id):
                update = learner.update(leased)
            backend.profiler.flush(boundary=f"{group_id}/update")
            buffer.ack(group_id)
            metrics.emit("update", group_id=group_id, **update)
            last_checkpoint = output / "checkpoints" / f"update-{index + 1:04d}"
            with events.span("checkpoint_save"):
                checkpoint.save(last_checkpoint, backend, learner, {
                    "run_id": run_id, "completed_updates": index + 1, "next_group": index + 1,
                    "rng_state": rng.getstate(), "buffer": buffer.state_dict(),
                    "config_sha256": config_hash, "sources_sha256": sources})
        result = {"status": "COMPLETED" if target == config["updates"] else "STOPPED_AT_CHECKPOINT",
                  "scope": scope, "new_groups": target - start,
                  "new_trajectories": (target - start) * config["group_size"],
                  "completed_updates": 0 if sample_only else target,
                  "policy_version": backend.version, "policy_sha256": backend.snapshot.sha256,
                  "weights_sha256": backend.snapshot.state()["weights_sha256"],
                  "run_wall_seconds_including_load": time.perf_counter() - run_started,
                  "workload_wall_seconds_including_checkpoints": time.perf_counter() - workload_started,
                  "checkpoint": str(last_checkpoint) if last_checkpoint else None}
        write_json(output / "summary.json", result)
        return result
    except Exception as exc:
        if backend is not None:
            try:
                backend.profiler.flush(boundary="failure")
            except Exception as profiling_error:
                exc.add_note(f"Failure profiling unavailable: {type(profiling_error).__name__}")
        write_json(output / "failure.json", {"status": "FAILED", "scope": scope,
                   "exception_type": type(exc).__name__, "message": str(exc),
                   "rejected": exc.record if isinstance(exc, LMRolloutFailure) else None,
                   "recovery": "Restart from last complete checkpoint into a new output directory"})
        raise
