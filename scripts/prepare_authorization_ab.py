"""Prepare paired Task113 configs and offline checks; never train or call an API."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FROZEN = ROOT / "_local_private_runs/task113_staged_acc8_20260906/final_retrieval_20260907_v1/training"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-path", type=Path, help="Measured path on the execution host; omit to retain the unverified historical path")
    parser.add_argument("--environment-check", action="store_true", help="Use the runner's fake-user, no-API environment check")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    from src.training.run_retail_agentic_grpo import (
        environment_only_preflight, validate_optimization_contract,
        validate_sft_manifest_binding,
    )
    from src.rl.retail_agentic_env import _validate_staged_reward_spec

    original = json.loads((FROZEN / "config.json").read_text(encoding="utf-8"))
    configs = {}
    for arm, version in (("control", "frozen_authorization_v3"), ("candidate", "cancel_ledger_v1")):
        config = deepcopy(original)
        if args.model_path:
            config["model"]["name_or_path"] = str(args.model_path.resolve())
        config["reward"]["staged_reward_spec"]["confirmation_diagnostic_version"] = version
        _validate_staged_reward_spec(config["reward"]["staged_reward_spec"])
        validate_optimization_contract(config, selected_task_count=1)
        configs[arm] = config
    a, b = deepcopy(configs["control"]), deepcopy(configs["candidate"])
    a["reward"]["staged_reward_spec"].pop("confirmation_diagnostic_version")
    b["reward"]["staged_reward_spec"].pop("confirmation_diagnostic_version")
    assert a == b
    if not args.model_path:
        assert a == original

    def save(name, value):
        with (out / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)

    for arm, config in configs.items():
        save(f"{arm}.json", config)
    data = original["data"]
    needed = [data["task_split"], data["openings"], data["openings_manifest"],
              original["model"]["training_data_manifest_path"]]
    files = {name: {"exists": (ROOT / name).is_file(),
                    "sha256": sha(ROOT / name) if (ROOT / name).is_file() else None} for name in needed}
    split = json.loads((ROOT / data["task_split"]).read_text(encoding="utf-8"))
    manifest_binding = validate_sft_manifest_binding(original["model"], split)
    model = Path(configs["control"]["model"]["name_or_path"])
    model_check = {"path": str(model), "exists": model.is_dir(), "hash_verified": False,
                   "expected_sha256": original["model"]["expected_sha256"]}
    if args.model_path and model.is_dir():
        from src.training.dirhash import directory_sha256
        model_check["actual_sha256"] = directory_sha256(model)
        model_check["hash_verified"] = model_check["actual_sha256"] == model_check["expected_sha256"]
        if not model_check["hash_verified"]:
            raise ValueError("Starting SFT model hash mismatch")
    checks = {}
    if args.environment_check:
        for arm in configs:
            try:
                checks[arm] = environment_only_preflight(out / f"{arm}.json")
            except Exception as exc:
                checks[arm] = {"status": "BLOCKED", "type": type(exc).__name__, "detail": str(exc)}
    evaluation = {
        "status": "PROPOSED_NOT_RUN", "scope": "TASK113_DEVELOPMENT_PAIRED_COMPARISON",
        "models": ["same_starting_sft", "control_final_step50", "candidate_final_step50"],
        "task_ids": ["113"], "opening_path": data["openings"],
        "user_model_alias": "deepseek/deepseek-chat", "user_seed": 20260902,
        "actor_seed": 2026110701, "sampling": {"groups": 8, "n": 4, "temperature": 0.8, "top_p": 1, "top_k": 0},
        "greedy_per_model": 1, "trajectories_per_model": 33, "total_trajectories": 99,
        "completion_budget": 8192, "max_customer_turns": 8, "max_tool_calls": 24,
        "primary_metrics": ["DB success", "user STOP", "authorization PASS/FAIL/REVIEW",
                            "unauthorized and duplicate writes", "refund factual errors", "system failures"],
        "scoring": "Freeze one common evaluation protocol before sampling; score all three models with it and retain raw transcripts for blind review. Do not compare training reward averages across arms.",
        "refund_diagnostic": "Use existing refund_timing_by_payment_v2 for all evaluation arms only; training refund rule stays historical v7.1.",
        "official_holdout_used": False,
    }
    save("evaluation_protocol.json", evaluation)
    raw = [json.loads(line) for line in (FROZEN / "raw_rollouts.jsonl").read_text(encoding="utf-8").splitlines()]
    historical_runtime = json.loads((FROZEN / "train_metrics.json").read_text(encoding="utf-8"))["train_runtime"]
    budget = {
        "training_rollouts": 800, "evaluation_rollouts": 99,
        "user_calls_hard_bound_without_retries_or_preflights": 899 * 8,
        "historical_customer_turns_per_rollout": sum(r["customer_turns"] for r in raw) / len(raw),
        "historical_one_arm_wall_hours": historical_runtime / 3600,
        "historical_two_arm_wall_hours_reference_only": 2 * historical_runtime / 3600,
        "a800_runtime_estimate": None, "gpu_hourly_price": None, "api_token_prices": None,
        "currency_budget": None,
        "reason": "Need measured A800 resources, current billing rates and verified SFT checkpoint before a priced run proposal.",
    }
    save("budget.json", budget)
    save("preflight.json", {"status": "BLOCKED_PENDING_REMOTE_INSPECTION_MODEL_AND_APPROVAL",
        "only_arm_difference": "reward.staged_reward_spec.confirmation_diagnostic_version",
        "optimization_contract": validate_optimization_contract(configs["control"], selected_task_count=1),
        "data_files": files, "sft_manifest_binding": manifest_binding, "model": model_check,
        "environment_checks": checks, "server_connected": False, "gpu_measured": False,
        "api_calls": 0, "training_started": False})
    save("manifest.json", {"project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_config_sha256": sha(FROZEN / "config.json"), "script_sha256": sha(Path(__file__)),
        "historical_metrics_sha256": sha(FROZEN / "train_metrics.json"),
        "outputs": {p.name: sha(p) for p in out.glob("*.json")},
        "command": subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        "api_calls": 0, "training_started": False})
    print(json.dumps({"output_dir": str(out), "environment_status": {k:v["status"] for k,v in checks.items()},
                      "model_hash_verified": model_check["hash_verified"], "training_started": False}))


if __name__ == "__main__":
    main()
