"""Compare uninterrupted local LM training with a one-step stop and managed resume."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ARCHIVE = Path(__file__).resolve().parent
ROOT = ARCHIVE.parents[1]
MINI = ROOT / "mini-agent-rl"
WEIGHT_ONLY = ROOT / "experiments/20261201_dpo_ppo_cpu_v1/runs/322e949f65d74be2b99cf79842d07af2/checkpoint"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_bytes())


def same_objects(a, b, torch):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_objects(a[k], b[k], torch) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same_objects(x, y, torch) for x, y in zip(a, b))
    return a == b


def cli(action, *args, error=None):
    proc = subprocess.run([sys.executable, "-m", "research_infra", action, *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
    if error:
        require(proc.returncode != 0 and error in proc.stderr, f"Expected {action} to reject {error}")
        return None
    if proc.returncode:
        raise RuntimeError(f"{action} failed: {proc.stderr[-700:]}")
    return json.loads(proc.stdout)


def measure(work):
    sys.path[:0] = [str(MINI), str(MINI / "tests")]
    import torch
    from lm_fixture import config, make_model
    from mini_agent_rl.llm.controller import run

    torch.set_num_threads(1)
    make_model(work / "fixture")
    spec = config(work / "fixture")
    cfg = work / "config.json"
    cfg.write_text(json.dumps(spec), encoding="utf-8")
    torch.manual_seed(spec["seed"])
    full = run(spec, work / "full")
    torch.manual_seed(spec["seed"])
    part = run(spec, work / "prefix", stop_after=1)
    checkpoint = Path(part["checkpoint"])
    options = ("--checkpoint", checkpoint, "--config", cfg)
    inspection = cli("inspect-checkpoint", *options)
    require(inspection["can_resume_training"] and inspection["completed_updates"] == 1 and
            inspection["has_learner_state"] and inspection["rng_state"], "Incomplete capability inspection")
    resumed = cli("resume", *options, "--output", work / "resumed")["resumed"]
    require(full["completed_updates"] == resumed["completed_updates"] == 2 and resumed["new_groups"] == 1,
            "Incorrect resume cursor")
    require(full["weights_sha256"] == resumed["weights_sha256"] and full["policy_sha256"] == resumed["policy_sha256"],
            "Final actor or policy differs")
    step1 = read(checkpoint / "manifest.json")["payload"]
    dp, rp = Path(full["checkpoint"]), Path(resumed["checkpoint"])
    left, right = (read(p / "manifest.json")["payload"] for p in (dp, rp))
    require(left["actor_sha256"] != step1["actor_sha256"] and step1["actor_sha256"] != step1["reference_sha256"],
            "Expected real updates on both sides of the checkpoint")
    require(left["reference_sha256"] == right["reference_sha256"] == step1["reference_sha256"] and
            left["rng_state"] == right["rng_state"] and left["next_group"] == right["next_group"] == 2,
            "Reference, sampling RNG or data cursor changed")
    states = [torch.load(p / "optimizer.pt", map_location="cpu", weights_only=True) for p in (dp, rp)]
    # torch's initial process RNG is set explicitly below. Categorical sampling
    # also has per-candidate seeds. Verify actual optimizer tensors, not ZIP bytes.
    require(same_objects(states[0]["optimizer"], states[1]["optimizer"], torch), "AdamW state differs")
    require(torch.equal(states[0]["torch_rng_state"], states[1]["torch_rng_state"]), "Torch RNG differs")

    wrong = work / "wrong.json"
    wrong.write_text(json.dumps({**spec, "learning_rate": spec["learning_rate"] * 2}), encoding="utf-8")
    cli("inspect-checkpoint", "--checkpoint", checkpoint, "--config", wrong, error="config/source mismatch")
    cli("resume", "--checkpoint", checkpoint, "--config", wrong, "--output", work / "bad_resume",
        error="config/source mismatch")
    require(not (work / "bad_resume").exists(), "Invalid resume created output")
    capabilities = cli("inspect-checkpoint", "--checkpoint", WEIGHT_ONLY)
    require(capabilities["can_reload_weights"] and not capabilities["can_resume_training"], "Weight-only label")
    cli("resume", "--checkpoint", WEIGHT_ONLY, "--output", work / "bad_weights", error="Weight-only")
    require(not (work / "bad_weights").exists(), "Weight-only resume created output")
    return {"schema_version": "managed-cpu-lm-resume-v1", "command": "python experiments/20261201_run_management_v1/verify_lm_resume.py",
            "packages": {p: version(p) for p in ("torch", "transformers", "safetensors")},
            "config": {k: v for k, v in spec.items() if k != "model_path"}, "fixture": "mini-agent-rl/tests/lm_fixture.py",
            "initial_actor_sha256": step1["reference_sha256"], "paused_actor_sha256": step1["actor_sha256"],
            "full_final_actor_sha256": full["weights_sha256"], "resumed_final_actor_sha256": resumed["weights_sha256"],
            "full_and_resumed_policy_sha256": full["policy_sha256"], "completed_before": 1, "completed_after": 2,
            "restored_new_groups": resumed["new_groups"], "optimizer_tensor_state_equal": True,
            "torch_and_sampling_rng_equal": True, "config_mismatch_rejected": True, "weight_only_resume_rejected": True,
            "paid_calls": 0, "device": "cpu",
            "fixture_source_sha256": hashlib.sha256((MINI / "tests/lm_fixture.py").read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", type=Path, help="optional unused output path")
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="managed-resume-", dir=output) as tmp:
        result = measure(Path(tmp))
    if args.write_report:
        with args.write_report.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    else:
        require(result == read(ARCHIVE / "lm_resume_check.json"), "Frozen receipt differs from recomputation")
    print(json.dumps({k: result[k] for k in ("completed_before", "completed_after", "resumed_final_actor_sha256")}))


if __name__ == "__main__":
    main()
