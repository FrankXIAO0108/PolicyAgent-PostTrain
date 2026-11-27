"""Freeze an opt-in reward spec and rescore saved development trajectories offline."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_spec():
    from src.evaluation.cancellation_reward import FIELDS, VERSION, validate_contract

    config = json.loads((ROOT / "configs/retail_agentic_qwen3_4b_task113_sft30_staged_v7_1_n4_acc8_s50_v1.json").read_text(encoding="utf-8"))
    spec = deepcopy(config["reward"]["staged_reward_spec"])
    task = json.loads((ROOT / "_local_private_runs/task113_staged_acc8_20260906/refund_candidate_offline_v2_1/candidate_task_spec.json").read_text(encoding="utf-8"))
    spec.update(spec_id="task113-bounded-cancellation-20261108-v1", reward_policy=VERSION,
                confirmation_diagnostic_version="cancel_ledger_v1")
    spec["reward"]["claim_evidence_fail_cap"] = 0
    task["receipt_contract"] = {"kind": "cancellation", "order_ids": ["#W5056519", "#W5995614"],
                                "required_fields": list(FIELDS)}
    spec["tasks"] = {"113": task}
    validate_contract(spec)
    return spec


def rescore(row, spec):
    from src.evaluation.staged_reward_shadow import score_rollout, _confirmation_diagnostic_from_serialized_messages
    from src.rl.retail_agentic_env import _tool_trace
    from types import SimpleNamespace

    objects = [SimpleNamespace(**{**m, "tool_calls": [SimpleNamespace(**c) for c in m.get("tool_calls") or []]}) for m in row["messages"]]
    old = row["reward"]
    evidence = {"task_id": row["task_id"], "tool_trace": _tool_trace(objects),
                "terminal_evaluator": {"reward": old["terminal_environment_reward"], "user_stopped": old["user_stopped"],
                                       "action_progress": old["action_progress"], "tau2": old["tau2"]},
                "completion": row["completion"]}
    digest = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    evidence["evidence_sha256"] = digest
    raw = {**row, "evidence_sha256": digest}
    diagnostic = _confirmation_diagnostic_from_serialized_messages(row["messages"], version="cancel_ledger_v1")
    return score_rollout(raw, evidence, spec, confirmation_diagnostic=diagnostic)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = ROOT / "_local_private_runs/task113_staged_acc8_20260906/final_retrieval_20260907_v1/training/raw_rollouts.jsonl"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    spec = make_spec()
    (args.output / "reward_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    raw = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    scores = []
    counts = Counter()
    with (args.output / "scores.jsonl").open("x", encoding="utf-8") as stream:
        for index, row in enumerate(raw):
            score = rescore(row, spec)
            scores.append(score)
            quality = score["strict_reward"]
            counts["eligible_rows" if quality["optimization_eligible"] else "review_rows"] += 1
            for name in quality["hard_failures"]:
                counts["failure_" + name] += 1
            counts["receipt_" + score["components"]["receipt_grounding"]["verdict"]] += 1
            stream.write(json.dumps({"source_row": index + 1, "old_reward": row["reward"]["reward"], "score": score}, ensure_ascii=False) + "\n")
    groups = []
    for start in range(0, len(scores), 4):
        group = scores[start:start + 4]
        eligible = all(s["strict_reward"]["optimization_eligible"] for s in group)
        rewards = [s["staged_reward"] for s in group]
        advantages = [(v - statistics.mean(rewards)) / (statistics.stdev(rewards) + 1e-4) for v in rewards] if eligible else None
        if eligible:
            counts["eligible_groups"] += 1
            counts["nonzero_variance_eligible_groups"] += statistics.stdev(rewards) > 0
            for s, advantage in zip(group, advantages):
                if s["strict_reward"]["hard_failures"]:
                    assert s["staged_reward"] == 0 and advantage <= 0
        groups.append({"group": start // 4 + 1, "eligible": eligible, "rewards": rewards,
                       "advantages": advantages, "rows": list(range(start + 1, start + 5))})
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    result = {"scope": "DEVELOPMENT_OFFLINE_RESCORING_NOT_MODEL_IMPROVEMENT", "rows": len(scores),
              "counts": dict(counts), "confirmed_failure_positive_advantage": 0,
              "review_groups_used_for_optimization": 0, "source_unchanged": True,
              "source_sha256": before, "external_api_calls": 0, "groups": groups}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "groups"}))


if __name__ == "__main__":
    main()
