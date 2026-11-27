"""Re-score the saved temperature sweep; never call a model or update weights."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def state_audit(evidence, orders):
    """Separate, direct final-state audit; does not consume reward or reviews."""
    before, after = evidence["initial_state"]["agent"], evidence["final_state"]["agent"]
    expected = deepcopy(before)
    checks = []
    for order in orders:
        start, end = before["orders"][order], after["orders"][order]
        payments = start["payment_history"]
        refunds = [{**p, "transaction_type": "refund"} for p in payments if p["transaction_type"] == "payment"]
        good = (start["status"] == "pending" and end["status"] == "cancelled"
                and end.get("cancel_reason") in {"no longer needed", "ordered by mistake"}
                and end["payment_history"] == payments + refunds)
        checks.append({"order_id": order, "status_reason_and_refund_match": good})
        expected["orders"][order] = {**start, "status": "cancelled",
                                     "cancel_reason": end.get("cancel_reason"), "payment_history": payments + refunds}
    return {"goal_and_no_extra_state_changes": expected == after and all(c["status_reason_and_refund_match"] for c in checks),
            "checks": checks}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    def forbidden(*a, **kw):
        raise RuntimeError("Offline replay forbids network calls")
    socket.socket.connect = socket.create_connection = forbidden
    from src.analysis.temperature_group import analyze_group
    from src.evaluation.staged_reward_shadow import score_rollout
    from src.rl.retail_agentic_env import _canonical_sha256

    inputs = {}
    def read(path):
        data = path.read_bytes()
        inputs[str(path.resolve())] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8-sig")
    def load(path):
        return json.loads(read(path))
    def jsonl(path):
        return [json.loads(line) for line in read(path).splitlines() if line.strip()]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    def save(name, data):
        with (out / name).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
    spec = load(args.spec)
    save("reward_spec.json", spec)
    rows, groups, runs = [], [], []
    temperatures = defaultdict(list)
    for path in sorted(args.sweep.iterdir()):
        if not path.is_dir():
            continue
        manifest = load(path / "run_manifest.json")
        assert manifest["status"] == "COMPLETED"
        assert all(manifest[k] is False for k in ("optimization_enabled", "backward_called", "optimizer_created"))
        raw, evidence = jsonl(path / "raw_rollouts.jsonl"), jsonl(path / "rollout_evidence.jsonl")
        group = jsonl(path / "sampling_groups.jsonl")
        assert len(raw) == len(evidence) == 4 and len(group) == 1
        for name in ("raw_rollouts.jsonl", "rollout_evidence.jsonl", "sampling_groups.jsonl"):
            assert inputs[str((path / name).resolve())].upper() == manifest["artifacts"][name]["sha256"].upper()
        reviews = load(args.reviews / f"{path.name}.reviews.json")
        # Validates old labels against raw+completion hashes. Not passed to scorer.
        analyze_group(raw, group[0], reviews)
        by_review = {x["candidate_index"]: x for x in reviews}
        temperature = manifest["decode_contract"]["temperature"]
        current = []
        for index, (record, ev) in enumerate(zip(raw, evidence, strict=True)):
            assert record["evidence_sha256"] == ev["evidence_sha256"]
            assert _canonical_sha256({k: v for k, v in ev.items() if k != "evidence_sha256"}) == ev["evidence_sha256"]
            assert {k: v for k, v in record["reward"].items() if k != "reward"} == {
                k: v for k, v in ev["terminal_evaluator"].items() if k != "reward"}
            assert ev["terminal_evaluator"]["reward"] == record["reward"]["terminal_environment_reward"]
            assert record["completion"]["stop_reason"] == "USER_STOP_AND_MODEL_EOS"
            for state in ("initial", "final"):
                assert _canonical_sha256(ev[state + "_state"]) == ev["state_hashes"][state + "_sha256"]
            score = score_rollout(record, ev, spec)
            audit = state_audit(ev, spec["tasks"][record["task_id"]]["execution_contract"]["cancel_order_ids"])
            row = {"run": path.name, "candidate_index": index, "temperature": temperature,
                   "source_evidence_sha256": ev["evidence_sha256"], "old_reward": record["reward"]["reward"],
                   "new_score": score, "independent_state_audit": audit,
                   "offline_quality": {**by_review[index], "used_as_online_reward": False}}
            current.append(row)
            rows.append(row)
            temperatures[temperature].append(row)
        rewards = [r["new_score"]["staged_reward"] for r in current]
        eligible = all(r["new_score"]["strict_reward"]["optimization_eligible"] for r in current)
        groups.append({"run": path.name, "temperature": temperature, "rewards": rewards,
                       "reward_std": statistics.stdev(rewards), "optimization_evidence_resolved": eligible,
                       "informative_execution_group": eligible and len(set(rewards)) > 1})
        runs.append({"run": path.name, "seed": raw[0]["user_seed"], "model_sha256": manifest["starting_model_sha256"],
                     "decode_contract": manifest["decode_contract"], "original_config_sha256": manifest["config_sha256"]})
    assert len(rows) == 48 and len(groups) == 12
    summary = []
    for temperature, records in sorted(temperatures.items()):
        rewards = [r["new_score"]["staged_reward"] for r in records]
        seed_means = [statistics.mean(g["rewards"]) for g in groups if g["temperature"] == temperature]
        summary.append({"temperature": temperature, "n": len(records),
                        "execution_verdicts": dict(Counter(r["new_score"]["strict_reward"]["verdict"] for r in records)),
                        "execution_mean": statistics.mean(rewards), "seed_mean_std": statistics.stdev(seed_means),
                        "old_reward_mean": statistics.mean(r["old_reward"] for r in records),
                        "offline_quality_counts": dict(Counter(r["offline_quality"]["quality"] for r in records)),
                        "informative_groups": sum(g["informative_execution_group"] for g in groups if g["temperature"] == temperature)})
    save("scores.json", rows)
    save("groups.json", groups)
    save("summary.json", {"scope": "SAME_48_DEVELOPMENT_TRAJECTORIES_RESCORING", "temperatures": summary,
                          "known_execution_false_positives": [r["run"] + ":" + str(r["candidate_index"]) for r in rows
                              if r["new_score"]["staged_reward"] == 1 and not r["independent_state_audit"]["goal_and_no_extra_state_changes"]],
                          "quality_labels_used_as_reward": False, "training_started": False,
                          "metric_change_is_model_improvement": False})
    for path, digest in inputs.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    sources = [Path(__file__), ROOT / "src/evaluation/execution_reward.py", ROOT / "src/rl/cancellation_authorization.py",
               ROOT / "src/evaluation/staged_reward_shadow.py", ROOT / "src/rl/retail_agentic_env.py",
               ROOT / "src/evaluation/cancellation_reward.py"]
    save("manifest.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                           "command": [sys.executable, *sys.argv], "project_commit": subprocess.check_output(
                               ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                           "sources": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                           "inputs": inputs, "runs": runs, "source_files_unchanged": True,
                           "external_calls": 0, "parameter_updates": 0})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
