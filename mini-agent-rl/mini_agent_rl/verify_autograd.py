"""Small reproducible CPU comparison; never installs or downloads anything."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .contracts import digest
from .controller import run, source_hashes, write_json


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compare_runs(left, right, tolerance):
    a, b = read_rows(left / "updates.jsonl"), read_rows(right / "updates.jsonl")
    if len(a) != len(b):
        raise AssertionError("Update counts differ")
    errors = {key: 0.0 for key in ("loss", "gradient", "logit_after", "advantage", "behavior_logprob")}
    for x, y in zip(a, b, strict=True):
        if x["rewards"] != y["rewards"] or x["policy_version"] != y["policy_version"]:
            raise AssertionError("Sampled reward/version differs")
        for key in ("loss", "gradient", "logit_after"):
            errors[key] = max(errors[key], abs(x[key] - y[key]))
        errors["advantage"] = max(errors["advantage"], *(abs(v - w) for v, w in zip(
            x["advantages"], y["advantages"], strict=True)))
    rows_a, rows_b = read_rows(left / "trajectories.jsonl"), read_rows(right / "trajectories.jsonl")
    for x, y in zip(rows_a, rows_b, strict=True):
        for key in ("task_id", "candidate_index", "seed", "policy_version", "token_ids", "model_mask", "reward"):
            if x[key] != y[key]:
                raise AssertionError(f"Behavior mismatch: {key}")
        errors["behavior_logprob"] = max(errors["behavior_logprob"], *(abs(v - w) for v, w in zip(
            x["behavior_logprobs"], y["behavior_logprobs"], strict=True)))
    if any(value > tolerance for value in errors.values()):
        raise AssertionError(f"Autograd parity exceeds {tolerance}: {errors}")
    return {"paired_updates": len(a), "paired_trajectories": len(rows_a), "max_absolute_errors": errors}


def verify(output: Path):
    if output.exists():
        raise FileExistsError(output)
    # Resolve the optional dependency before creating any run directory.
    from .torch_learner import torch

    config_path = Path(__file__).resolve().parents[1] / "configs/toy.json"
    template = json.loads(config_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    tolerance = 1e-12
    cases = []
    write_json(output / "manifest.json", {
        "scope": "CPU_SCALAR_AUTOGRAD_PARITY_NOT_LLM_OR_PERFORMANCE_BENCHMARK",
        "sources_sha256": source_hashes(), "torch_version": torch.__version__,
        "device": "cpu", "dtype": "float64", "paid_api": False, "gpu": False,
        "base_config_sha256": digest(template), "seeds": [7, 17, 29],
        "initial_logits": [-2., 0., 2.], "updates_per_run": 4,
        "absolute_tolerance": tolerance,
    })
    for logit in (-2., 0., 2.):
        for seed in (7, 17, 29):
            case_dir = output / f"logit_{logit:g}_seed_{seed}"
            config = {**template, "updates": 4, "seed": seed, "initial_logit": logit}
            run({**config, "learner": "analytic"}, case_dir / "analytic")
            run({**config, "learner": "torch"}, case_dir / "torch")
            comparison = compare_runs(case_dir / "analytic", case_dir / "torch", tolerance)
            cases.append({"seed": seed, "initial_logit": logit, **comparison})
    config = {**template, "updates": 4, "initial_logit": 0., "learner": "torch"}
    stopped = run(deepcopy(config), output / "resume_part", stop_after=2)
    resumed = run(deepcopy(config), output / "resume_rest", resume=Path(stopped["checkpoint"]))
    full_dir = output / "logit_0_seed_7/torch"
    full = json.loads((full_dir / "summary.json").read_text(encoding="utf-8"))
    resumed_rows = read_rows(output / "resume_part/updates.jsonl") + read_rows(output / "resume_rest/updates.jsonl")
    exact_resume = (resumed["policy_sha256"] == full["policy_sha256"] and
                    [row["rewards"] for row in resumed_rows] ==
                    [row["rewards"] for row in read_rows(full_dir / "updates.jsonl")])
    if not exact_resume:
        raise AssertionError("Resumed torch run differs from uninterrupted run")
    summary = {"status": "PASSED", "scope": "CPU_SCALAR_AUTOGRAD_PARITY",
               "cases": cases, "paired_updates": sum(c["paired_updates"] for c in cases),
               "paired_trajectories": sum(c["paired_trajectories"] for c in cases),
               "max_absolute_errors": {key: max(c["max_absolute_errors"][key] for c in cases)
                                       for key in cases[0]["max_absolute_errors"]},
               "torch_resume_bitwise_snapshot_match": exact_resume,
               "artifacts": {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(output.rglob("*")) if p.is_file()}}
    write_json(output / "summary.json", summary)
    return {key: summary[key] for key in ("status", "paired_updates", "paired_trajectories",
                                         "max_absolute_errors", "torch_resume_bitwise_snapshot_match")}
