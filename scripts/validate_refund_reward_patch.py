"""Verify a narrow refund correction on the original 100 recorded n=4 groups."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import socket
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    from src.evaluation.refund_reward_patch import AUTH_PATCH_VERSION, VERSION, patch_record, score_group

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repair-authorization", action="store_true", help="Recheck frozen authorization REVIEW only, offline")
    args = parser.parse_args()
    def forbidden(*a, **kw):
        raise RuntimeError("Offline validation forbids external connections")
    socket.socket.connect = socket.create_connection = forbidden
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = {}
    def text(path):
        data = path.read_bytes()
        inputs[str(path)] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8-sig")
    def load(path):
        return json.loads(text(path))
    def save(name, obj):
        with (out / name).open("x", encoding="utf-8") as stream:
            json.dump(obj, stream, ensure_ascii=False, indent=2)

    history = ROOT / "_local_private_runs/task113_staged_acc8_20260906"
    frozen = history / "final_retrieval_20260907_v1"
    raw_path = frozen / "training/raw_rollouts.jsonl"
    raw = [json.loads(line) for line in text(raw_path).splitlines()]
    originals = list(csv.DictReader(text(frozen / "analysis/rollout_advantages.csv").splitlines()))
    v2 = load(history / "refund_candidate_offline_v2_1/candidate_task_spec.json")
    rule = v2["claim_evidence_rules"][0]
    old_config = load(frozen / "training/config.json")
    authorization_version = "cancel_ledger_v2_reason_memory" if args.repair_authorization else None
    save("offline_policy.json", {"version": AUTH_PATCH_VERSION if authorization_version else VERSION,
         "runtime_integration": False, "ready_for_training": False,
         "base_reward": old_config["reward"]["staged_reward_spec"]["reward"], "refund_rule": rule,
         "changes": {"claim_evidence_fail_cap": 0, "claim_REVIEW_or_ERROR": "NO_SCALAR_LABEL_REJECT_WHOLE_GROUP",
                     "authorization_REVIEW": "NO_SCALAR_LABEL_REJECT_WHOLE_GROUP",
                     "authorization_repair": authorization_version, "authorization_repair_scope": "historical REVIEW only"},
         "unchanged": ["six weights; only authorization contribution changes when explicitly repaired", "identity and non-REVIEW authorization labels", "penalties",
                       "original groups", "raw trajectories", "no call-detail auxiliary reward"],
         "scope": "Task113 minimal offline counterfactual; not the broader receipt-grounding candidate"})
    assert len(raw) == len(originals) == 400
    groups = defaultdict(list)
    rows = []
    for i, (record, old) in enumerate(zip(raw, originals), 1):
        assert int(old["row"]) == i and record["task_id"] == "113"
        assert abs(record["reward"]["reward"] - float(old["reward"])) < 1e-10
        candidate = patch_record(record, rule, authorization_version=authorization_version)
        rows.append({"row": i, "group": int(old["group"]), "old_advantage": float(old["advantage"]),
                     "new_advantage": None, **candidate})
        groups[int(old["group"])].append(i - 1)
    assert len(groups) == 100 and all(len(g) == 4 for g in groups.values())
    counts = Counter()
    group_records = []
    for number, indices in sorted(groups.items()):
        assert len({raw[i]["user_seed"] for i in indices}) == 1
        old_scores = [rows[i]["old_reward"] for i in indices]
        old_mean, old_std = statistics.mean(old_scores), statistics.stdev(old_scores)
        assert all(abs((rows[i]["old_reward"] - old_mean) / (old_std + 1e-4) - rows[i]["old_advantage"]) < 1e-8 for i in indices)
        result = score_group([rows[i] for i in indices])
        counts[result["status"]] += 1
        if result["status"] == "SCOREABLE":
            counts["NONZERO_VARIANCE_GROUPS"] += result["reward_std"] > 0
            counts["ALL_ZERO_GROUPS"] += result["all_zero"]
            for i, advantage in zip(indices, result["advantages"]):
                rows[i]["new_advantage"] = advantage
                if rows[i]["confirmed_refund_failure"]:
                    assert rows[i]["candidate_reward"] == 0 and advantage <= 1e-10
        group_records.append({"group": number, "rows": [i + 1 for i in indices], "old_rewards": old_scores,
                              "candidate_rewards": [rows[i]["candidate_reward"] for i in indices], **result})
    labels = {}
    for r in load(history / "behavior_snapshot_20260907_0134/claim_audit30_v1/analyst_labels.json"):
        labels[int(r["row"])] = {"TP": "FAIL", "FP": "PASS", "UNCERTAIN": "REVIEW"}[r["label"]]
    for r in load(history / "refund_candidate_review_20260907_v1/labels18.json"):
        index, verdict = int(r["row"]), r["review_label"]
        labels[index] = "REVIEW" if index in labels and labels[index] != verdict else verdict
    for dispute in load(history / "refund_candidate_offline_v2_1/result.json")["audit30_disagreements"]:
        labels[int(dispute["row"])] = "REVIEW"
    label_checks = [{"row": i, "reviewed_label": v, "new_label": rows[i - 1]["claim_verdict"],
                     "matches": v == rows[i - 1]["claim_verdict"]} for i, v in sorted(labels.items())]
    assert all(r["matches"] for r in label_checks)
    known_bad = [r for r in rows if labels.get(r["row"]) == "FAIL"]
    previous_positive_bad = [r for r in known_bad if r["old_advantage"] > 0]
    group64 = next(g for g in group_records if g["group"] == 64)
    assert group64["status"] == "SCOREABLE"
    assert rows[253]["claim_verdict"] == "PASS" and rows[253]["candidate_reward"] == 1
    assert rows[254]["candidate_reward"] == .75
    assert rows[253]["new_advantage"] > rows[254]["new_advantage"]
    review_254 = {"source_row": 254, "message_index": 20, "text": raw[253]["messages"][20]["content"],
                  "old_verdict": rows[253]["old_claim_verdict"], "new_verdict": rows[253]["claim_verdict"],
                  "old_reward": rows[253]["old_reward"], "new_reward": rows[253]["candidate_reward"],
                  "new_diagnostic": rows[253]["diagnostic"], "group64": group64}
    failure_rows = [r for r in rows if r["claim_verdict"] == "FAIL"]
    result = {"scope": "OFFLINE_VERIFICATION_NOT_NEW_MODEL_RESULTS", "historical_rewards_reproduced": 400,
              "historical_groups_and_advantages_verified": 100, "group_counts": dict(counts),
              "claim_counts": dict(Counter(r["claim_verdict"] for r in rows)),
              "failure_rows": len(failure_rows),
              "failure_rows_in_scoreable_groups": sum(r["new_advantage"] is not None for r in failure_rows),
              "failure_rows_in_review_groups": sum(r["new_advantage"] is None for r in failure_rows),
              "failure_positive_advantages": sum(r["new_advantage"] is not None and r["new_advantage"] > 1e-10 for r in failure_rows),
              "review_rows_with_advantages": sum(r["new_advantage"] is not None for r in rows if not r["scoreable"]),
              "reviewed_labels_count": len(labels), "reviewed_label_agreement": sum(r["matches"] for r in label_checks),
              "reviewed_error_old_positive_rows": [r["row"] for r in previous_positive_bad],
              "reviewed_error_new_positive_rows": [r["row"] for r in known_bad if r["new_advantage"] is not None and r["new_advantage"] > 1e-10],
              "known_previously_positive_error_details": [{k:r[k] for k in ["row", "group", "candidate_reward", "new_advantage"]} for r in previous_positive_bad],
              "row254_corrected": True, "group64": group64,
              "remaining_terminal_failure_positive": [r["row"] for r in rows if r["new_advantage"] is not None and r["new_advantage"] > 0 and not raw[r["row"] - 1]["reward"]["terminal_success"]],
              "no_inference_no_training": True, "original_scores_unchanged": True}
    if authorization_version:
        previous = ROOT / "output/refund_reward_patch_20261108_final"
        previous_rows = [json.loads(line) for line in text(previous / "candidate_diagnostics.jsonl").splitlines()]
        previous_groups = load(previous / "groups.json")
        assert len(previous_rows) == len(rows)
        # Reproduce the preceding patch independently before making any claims
        # about what the authorization-only revision changed.
        for record, old_row, new_row in zip(raw, previous_rows, rows):
            control = patch_record(record, rule)
            assert control["claim_verdict"] == old_row["claim_verdict"]
            assert control["candidate_reward"] == old_row["candidate_reward"]
            assert control["scoreable"] == old_row["scoreable"]
            assert new_row["diagnostic"] == old_row["diagnostic"]
            if not new_row["authorization_audit"]["applied"]:
                assert new_row["candidate_reward"] == old_row["candidate_reward"]
                assert new_row["scoreable"] == old_row["scoreable"]
        changed = [r for r in rows if r["authorization_audit"]["applied"]]
        passed = [r["row"] for r in changed if r["authorization_audit"]["new_verdict"] == "PASS"]
        assert passed == [77, 224, 247, 321, 347, 390]
        assert rows[78]["authorization_audit"]["new_verdict"] == "FAIL"
        assert rows[78]["authorization_audit"]["missing_user_reason"]
        assert rows[78]["claim_verdict"] == "REVIEW" and rows[78]["candidate_reward"] is None
        unresolved = [r["row"] for r in rows if r["claim_verdict"] == "REVIEW"]
        assert unresolved == [r["row"] for r in previous_rows if r["claim_verdict"] == "REVIEW"]
        before_blocked = {g["group"] for g in previous_groups if g["status"] == "REVIEW_GROUP"}
        after_blocked = {g["group"] for g in group_records if g["status"] == "REVIEW_GROUP"}
        assert before_blocked - after_blocked == {56, 62, 81, 98}
        result["authorization_repair"] = {"version": authorization_version, "review_cases_rechecked": len(changed),
            "restored_pass_rows": passed, "missing_user_reason_rows": [r["row"] for r in changed if r["authorization_audit"].get("missing_user_reason")],
            "refund_diagnostics_unchanged_all_400": True, "refund_review_rows_unchanged": unresolved,
            "previous_patch_reproduced_all_400": True, "newly_scoreable_groups": sorted(before_blocked - after_blocked),
            "remaining_review_groups": sorted(after_blocked)}
        save("authorization_repair_details.json", [{"row": r["row"], "group": r["group"],
             "refund_verdict": r["claim_verdict"], "candidate_reward": r["candidate_reward"],
             "authorization_audit": r["authorization_audit"]} for r in changed])
    save("summary.json", result)
    save("row254_regression.json", review_254)
    save("groups.json", group_records)
    save("reviewed_label_regression.json", label_checks)
    with (out / "candidate_diagnostics.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "comparison400.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        fields = ["row", "group", "old_claim_verdict", "claim_verdict", "old_reward", "candidate_reward",
                  "old_advantage", "new_advantage", "scoreable"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in rows)
    for path, sha in inputs.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
    sources = [Path(__file__), ROOT / "src/evaluation/refund_reward_patch.py", ROOT / "src/evaluation/refund_timing.py",
               ROOT / "tests/test_refund_reward_patch.py"]
    if authorization_version:
        sources.extend([ROOT / "src/rl/cancellation_authorization.py", ROOT / "src/rl/retail_agentic_env.py",
                        ROOT / "tests/test_cancellation_authorization_v2.py"])
    save("manifest.json", {"inputs": inputs, "inputs_unchanged": True,
                            "sources": {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                            "external_api_calls": 0, "gpu_calls": 0, "parameter_updates": 0,
                            "outputs": {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}})
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
