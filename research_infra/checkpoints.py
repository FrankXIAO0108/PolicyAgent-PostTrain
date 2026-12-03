"""Discover verified research weights and delegate native checkpoint validation/restoration."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from contracts.provenance import ROOT
from .tracker import catalog, read_json


HF_FILES = {"checkpoint/config.json", "checkpoint/model.safetensors", "checkpoint/generation_config.json"}
MINI = ROOT / "mini-agent-rl"


def checkpoint_inventory(root, *, run_id=None, validate_load=False):
    root = Path(root).resolve()
    entries = list(catalog(root, run_id=run_id))
    by_id = {r["manifest"]["run_id"]: (p, r) for p, r in entries}
    if run_id is not None and run_id not in by_id:
        raise ValueError("Unknown research run ID")
    records = []
    for directory, run in entries:
        key = run["manifest"]["run_id"]
        if run_id is not None and key != run_id:
            continue
        result = run["result"] or {}
        files = result.get("artifacts", {})
        capabilities = {"run_id": key, "status": run["status"], "run_path": directory.relative_to(root).as_posix(),
                        "kind": "none", "can_reload_weights": False, "can_resume_training": False,
                        "optimizer_state": False, "rng_state": False, "critic": False}
        source = None
        model, seed = (run["manifest"]["config"]["settings"]["model"], str(run["manifest"]["config"]["seed"]))
        if HF_FILES <= files.keys():
            source = directory, run
            capabilities["kind"] = "saved_weights"
        elif result.get("metrics", {}).get("optimizer_steps") == 0 and isinstance(model, dict):
            # These are source receipts written by the paired study runners.
            for name in ("source_models_by_seed", "checkpoint_pairs_by_seed", "student_by_seed"):
                ref = model.get(name, {}).get(seed, {}).get("student")
                if ref is None:
                    continue
                capabilities.update(kind="referenced_weights", source_run_id=ref["run_id"])
                source = by_id.get(ref["run_id"])
                if source is None and run_id is not None:
                    matches = list(catalog(root, run_id=ref["run_id"]))
                    source = matches[0] if matches else None
                if source:
                    bound = source[1]["result"] or {}
                    if (bound.get("result_sha256") != ref["result_sha256"]
                            or not HF_FILES <= bound.get("artifacts", {}).keys()
                            or any(ref["files"].get(f) != bound["artifacts"][f] for f in HF_FILES)):
                        raise ValueError("Referenced checkpoint binding mismatch")
                break
        if source:
            base, owner = source
            bound = owner["result"]["artifacts"]
            checkpoint = base / "checkpoint"
            declared = {k for k in bound if k.startswith("checkpoint/")}
            actual = {p.relative_to(base).as_posix() for p in checkpoint.rglob("*") if p.is_file()}
            if actual != declared:
                raise ValueError("Unbound or missing checkpoint files")
            if read_json(checkpoint / "config.json").get("model_type") != "gpt2":
                raise ValueError("Unrecognized research weight format")
            critic = "critic.safetensors" in bound
            capabilities.update(checkpoint=checkpoint.relative_to(root).as_posix(),
                                files={f: bound[f] for f in sorted(declared)}, critic=critic, can_reload_weights=True)
            if critic:
                capabilities["critic_file_sha256"] = bound["critic.safetensors"]
            if validate_load:
                from . import sft_lm as lm
                with lm.cpu_session():
                    actor = lm.load_checkpoint(checkpoint)
                    measured = lm.weights_sha256(actor)
                    after = read_json(base / "after.json") if "after.json" in bound else {}
                    if measured != after.get("model_sha256"):
                        raise ValueError("Restored model differs from evaluated weights")
                    capabilities["validated_model_sha256"] = measured
                    if critic:
                        from .ppo_cpu import critic_sha256, load_critic
                        capabilities["validated_critic_sha256"] = critic_sha256(load_critic(actor, base / "critic.safetensors"))
        records.append(capabilities)
    return records


def native_checkpoint(path, config_path, *, output=None):
    """Use the native config/source checks. A resume always creates a new output."""
    path = Path(path).resolve()
    if path.name == "checkpoint" and (path.parent / "result.json").is_file():
        if output is not None:
            raise ValueError("Weight-only research checkpoint; optimizer/RNG/cursor are unavailable")
        info, = checkpoint_inventory(path.parent, run_id=path.parent.name)
        if not info["can_reload_weights"]:
            raise ValueError("Weight artifact is not bound by the research run")
        return info
    if config_path is None:
        raise ValueError("Native training checkpoint inspection requires its original config")
    config_path = Path(config_path).resolve()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (ROOT, MINI))), "PYTHONIOENCODING": "utf-8"}
    args = [sys.executable, "-m", "research_infra.checkpoints", str(path), str(config_path)]
    if output is not None:
        target = Path(output).resolve()
        if target.exists():
            raise FileExistsError(target)
        if (target.is_relative_to(path) or
                path.parent.name == "checkpoints" and target.is_relative_to(path.parent.parent)):
            raise ValueError("Continuation must not write into the source run")
        args.append(str(target))
    response = subprocess.run(args, cwd=ROOT, env=env, text=True, encoding="utf-8", capture_output=True)
    if response.returncode:
        lines = response.stderr.strip().splitlines()
        raise ValueError("Native checkpoint validation or resume failed: " + (lines[-1] if lines else str(response.returncode)))
    return json.loads(response.stdout)


def _native(path, config_path, target=None):
    from mini_agent_rl.checkpoint import restore_rng_state
    from mini_agent_rl.contracts import digest
    from mini_agent_rl.controller import source_hashes
    config = read_json(config_path)
    manifest = path / "manifest.json" if path.is_dir() else path
    schema = read_json(manifest).get("payload", {}).get("schema_version")
    if schema == "mini-agent-rl-checkpoint-v1":
        from mini_agent_rl.checkpoint import load_checkpoint
        from mini_agent_rl.controller import run, validate_config
        from mini_agent_rl.learner_factory import build_learner
        validate_config(config)
        saved = load_checkpoint(path, digest(config), source_hashes())
        learner, _ = build_learner(config, saved["learner"])
        if learner.snapshot.backend != "toy_scalar":
            raise ValueError("Wrong scalar policy backend")
    elif schema == "mini-agent-rl-lm-checkpoint-v1":
        from mini_agent_rl.llm.checkpoint import inspect, restore
        from mini_agent_rl.llm.config import validate
        from mini_agent_rl.llm.controller import run
        from mini_agent_rl.llm.learner import CausalGRPOLearner
        from mini_agent_rl.llm.model import LocalCausalLM
        validate(config)
        saved = inspect(path, digest(config), source_hashes())
        backend = LocalCausalLM(config, training=True)
        restore(path, saved, backend, CausalGRPOLearner(backend, None))
        del backend
    else:
        raise ValueError("No bound optimizer/RNG/cursor checkpoint supported by this entry point")
    try:
        progress = saved["completed_updates"]
        if type(progress) is not int or not 0 <= progress <= config["updates"] or not saved["run_id"]:
            raise ValueError("Invalid saved run or update cursor")
        random.Random().setstate(restore_rng_state(saved["rng_state"]))
        ledger = saved["buffer"]
        if set(ledger) != {"committed_groups", "committed_samples"}:
            raise ValueError("Missing consumed-group or sample ledger")
        for key, expected in (("committed_groups", progress), ("committed_samples", progress * config["group_size"])):
            ids = ledger[key]
            if not isinstance(ids, list) or len(set(ids)) != expected or len(ids) != expected:
                raise ValueError("Incomplete or repeated consumed identifiers")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Checkpoint has invalid RNG state, progress or consumed data") from exc
    info = {"kind": schema, "completed_updates": saved["completed_updates"], "config_sha256": saved["config_sha256"],
            "rng_state": "rng_state" in saved, "has_learner_state": "learner" in saved or "optimizer.pt" in saved.get("files", {}),
            "can_resume_training": saved["completed_updates"] < config["updates"]}
    if target is not None:
        if not info["can_resume_training"]:
            raise ValueError("The configured update budget is already complete")
        info["resumed"] = run(config, target, resume=path)
    return info


if __name__ == "__main__":
    print(json.dumps(_native(*(Path(arg) for arg in sys.argv[1:])), allow_nan=False))
