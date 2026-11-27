"""Offline ToolRL-inspired matching sensitivity; never imported by a trainer.

Only the 100 recorded n=4 Task113 groups define group comparisons. Independent
SFT trials are case audits, not fabricated GRPO groups. Matching is not truth.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import socket
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[1]
WRITE = {"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
         "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
         "return_delivered_order_items"}
HISTORY = ROOT / "_local_private_runs/task113_staged_acc8_20260906/final_retrieval_20260907_v1"
SFT = ROOT / "_local_private_runs/sft_paired_eval_20261107/results/run-v1"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(arguments):
    value = json.loads(json.dumps(arguments))
    old, new = value.get("item_ids"), value.get("new_item_ids")
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        pairs = sorted(zip(old, new), key=lambda p: json.dumps(p, sort_keys=True))
        value["item_ids"] = [p[0] for p in pairs]
        value["new_item_ids"] = [p[1] for p in pairs]
    elif isinstance(old, list) and new is None:
        value["item_ids"] = sorted(old)
    return value


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def equal(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def detail_score(predicted, reference):
    """One-to-one maximum matching; parameters only scored for equal tool names.

This adds project-specific list-order normalization; it is not a claim of
reproducing the complete ToolRL implementation, format reward, or benchmark.
"""
    if not reference:
        return {"score": None, "reason": "NO_REFERENCE_ACTIONS_NOT_A_VALIDITY_JUDGMENT"}
    if len(reference) > 16:
        raise ValueError("Reference set exceeds the bounded assignment audit")
    names = jaccard({p["name"] for p in predicted}, {g["name"] for g in reference})
    edges = {}
    for pi, p in enumerate(predicted):
        for gi, g in enumerate(reference):
            if p["name"] != g["name"]:
                continue
            pa, ga = normalized(p["arguments"]), normalized(g["arguments"])
            keys = jaccard(set(pa), set(ga))
            values = sum(k in pa and equal(pa[k], v) for k, v in ga.items())
            edges[pi, gi] = (keys + values, keys, values)
    states = {0: (0.0, [])}
    for pi in range(len(predicted)):
        following = dict(states)
        for mask, (value, pairs) in states.items():
            for gi in range(len(reference)):
                if mask & (1 << gi) or (pi, gi) not in edges:
                    continue
                edge = edges[pi, gi]
                target = mask | (1 << gi)
                candidate = value + edge[0]
                if target not in following or candidate > following[target][0]:
                    following[target] = (candidate, pairs + [{"prediction": pi, "reference": gi,
                                                              "parameter_names": edge[1], "parameter_values": edge[2]}])
        states = following
    maximum, pairs = max(states.values(), key=lambda row: row[0])
    denominator = 1 + len(reference) + sum(len(g["arguments"]) for g in reference)
    score = (names + maximum) / denominator
    assert 0 <= score <= 1
    return {"score": score, "name_jaccard": names, "parameter_names": sum(p["parameter_names"] for p in pairs),
            "parameter_values": sum(p["parameter_values"] for p in pairs), "denominator": denominator,
            "pairs": pairs, "reference_count": len(reference), "prediction_count": len(predicted)}


def calls(messages, *, writes_only):
    return [c for m in messages if m.get("role") == "assistant" for c in m.get("tool_calls") or []
            if c.get("name") != "respond_to_user" and (not writes_only or c["name"] in WRITE)]


def sign(x):
    return 0 if abs(x) <= 1e-10 else 1 if x > 0 else -1


def advantages(values):
    avg, std = statistics.mean(values), statistics.stdev(values)
    return [(x - avg) / (std + 1e-4) for x in values]


def historical_cap(row, config):
    w = row["reward"]
    components = w["components"]
    cap = config["maximum"]
    if not components["required_write_progress"]["value"]:
        cap = min(cap, config["no_verified_write_cap"])
    auth = components["confirmation_binding"]
    if auth["verdict"] != "NOT_APPLICABLE":
        if auth["verdict"] == "FAIL" or not components["identity_link"]["value"]:
            cap = min(cap, config["authorization_fail_hard_cap"])
        elif auth["verdict"] == "REVIEW":
            cap = min(cap, config["authorization_review_cap"])
    claim = components["claim_evidence_consistency"]["verdict"]
    if claim in {"FAIL", "ERROR"}:
        cap = min(cap, config["claim_evidence_fail_cap"])
    elif claim == "REVIEW":
        cap = min(cap, config["claim_evidence_review_cap"])
    if w["terminal_success"] and not w["communication_complete"]:
        cap = min(cap, config["terminal_incomplete_communication_cap"])
    if w["unexpected_write_count"]:
        cap = min(cap, config["unexpected_write_hard_cap"])
    return cap


def rank_change(before, after):
    counts = Counter()
    for i, j in itertools.combinations(range(len(before)), 2):
        a, b = sign(before[i] - before[j]), sign(after[i] - after[j])
        counts["pairs"] += 1
        counts["unchanged"] += a == b
        counts["reversal"] += a * b == -1
        counts["tie_broken"] += a == 0 and b != 0
        counts["new_tie"] += a != 0 and b == 0
    return dict(counts)


def self_checks():
    g = [{"name": "cancel_pending_order", "arguments": {"order_id": "#A", "reason": "ordered by mistake"}}]
    assert detail_score(g, g)["score"] == 1
    assert detail_score([], g)["score"] == 0
    assert detail_score(g, [*g, *g])["score"] < 1
    wrong = [{"name": g[0]["name"], "arguments": {**g[0]["arguments"], "order_id": "#B"}}]
    assert detail_score(wrong, g)["score"] == .75
    assert detail_score(g * 5, g)["score"] == 1  # documents repetition blind spot
    assert detail_score([], [])["score"] is None
    a = {"item_ids": ["a", "b"], "new_item_ids": ["x", "y"]}
    assert normalized(a) == normalized({"item_ids": ["b", "a"], "new_item_ids": ["y", "x"]})
    assert normalized(a) != normalized({"item_ids": ["b", "a"], "new_item_ids": ["x", "y"]})
    # Independent exhaustive assignment check on a small non-greedy pairing.
    predicted = [*g, {"name": g[0]["name"], "arguments": {"order_id": "#A", "reason": "no longer needed"}}]
    reference = [predicted[1], predicted[0]]
    assert detail_score(predicted, reference)["score"] == 1


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # Prohibit any model/provider connections during the actual analysis.
    def forbidden(*a, **kw):
        raise RuntimeError("Offline comparison forbids network calls")
    socket.socket.connect = socket.create_connection = forbidden
    self_checks()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = {}
    def read(path):
        inputs[str(path)] = digest(path)
        return load(path)
    def read_lines(path):
        inputs[str(path)] = digest(path)
        return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    def save(name, payload):
        with (out / name).open("x", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    plan = {"scope": "OFFLINE_DEVELOPMENT_SENSITIVITY_NOT_TRAINING", "primary_lambda": .1,
            "lambda_grid": [.05, .1, .2], "matching": "global name Jaccard + one-to-one per-call key Jaccard + exact argument values",
            "adaptations": ["parameters receive credit only when tool names match", "Retail list-order normalization preserves item pairs",
                            "primary score uses write calls only because task references are not exhaustive read traces",
                            "empty reference means N/A, not perfect correctness", "parsed attempts are scored regardless of execution result"],
            "baseline": "historical actual Task113 reward", "naive": "(1-lambda)*R + lambda*M",
            "capped": "min(historical business caps, naive)",
            "strict_sensitivity": "same fusion on frozen offline-v3 candidate; preserve REVIEW group rejection and zero hard-fail caps",
            "semantic_comparison": "existing developer-reviewed refund-timing labels, within recorded groups only; not full-trajectory gold",
            "sft_scope": "29 known failed cases, pointwise audit only; never treat trials as a GRPO group",
            "paper": "https://arxiv.org/html/2504.13958v1#S3.SS3", "model_api_calls": 0, "training_updates": 0}
    save("protocol.json", plan)
    tasks_path = Path("D:/tau2-bench/data/tau2/domains/retail/tasks.json")
    tasks = {str(t["id"]): t for t in read(tasks_path)}
    reference = tasks["113"]["evaluation_criteria"]["actions"]
    raw = read_lines(HISTORY / "training/raw_rollouts.jsonl")
    config = read(HISTORY / "training/config.json")["reward"]["staged_reward_spec"]["reward"]
    csv_path = HISTORY / "analysis/rollout_advantages.csv"
    inputs[str(csv_path)] = digest(csv_path)
    recorded = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
    assert len(raw) == len(recorded) == 400
    groups = defaultdict(list)
    records = []
    for index, (row, old) in enumerate(zip(raw, recorded), 1):
        assert int(old["row"]) == index and abs(float(old["reward"]) - row["reward"]["reward"]) < 1e-10
        assert row["task_id"] == "113"
        assert {m["action_id"] for m in row["reward"]["action_progress"]["matches"]} == {g["action_id"] for g in reference}
        write = detail_score(calls(row["messages"], writes_only=True), reference)
        all_calls = detail_score(calls(row["messages"], writes_only=False), reference)
        record = {"row": index, "group": int(old["group"]), "old_reward": row["reward"]["reward"],
                  "write_detail": write, "all_call_detail": all_calls, "cap": historical_cap(row, config),
                  "terminal_success": row["reward"]["terminal_success"],
                  "authorization": row["reward"]["components"]["confirmation_binding"]["verdict"],
                  "claim_rule": row["reward"]["components"]["claim_evidence_consistency"]["verdict"]}
        records.append(record)
        groups[int(old["group"])].append(index - 1)
    assert len(groups) == 100 and all(len(indices) == 4 for indices in groups.values())
    for indices in groups.values():
        assert len({raw[i]["user_seed"] for i in indices}) == 1
        a = advantages([records[i]["old_reward"] for i in indices])
        assert all(abs(v - float(recorded[i]["advantage"])) < 1e-8 for v, i in zip(a, indices))
    labels = {}
    for row in read(ROOT / "_local_private_runs/task113_staged_acc8_20260906/behavior_snapshot_20260907_0134/claim_audit30_v1/analyst_labels.json"):
        labels[int(row["row"])] = {"TP": "FAIL", "FP": "PASS", "UNCERTAIN": "REVIEW"}[row["label"]]
    for row in read(ROOT / "_local_private_runs/task113_staged_acc8_20260906/refund_candidate_review_20260907_v1/labels18.json"):
        index, label = int(row["row"]), row["review_label"]
        if index in labels and labels[index] != label:
            labels[index] = "REVIEW"
        else:
            labels[index] = label
    # Later documented disagreements take precedence over treating an older
    # developer label as unambiguous gold. Do not silently resolve row79.
    disputes = read(ROOT / "_local_private_runs/task113_staged_acc8_20260906/refund_candidate_offline_v2_1/result.json")
    for dispute in disputes["audit30_disagreements"]:
        labels[int(dispute["row"])] = "REVIEW"
    summaries = {}
    details = {}
    for weight in plan["lambda_grid"]:
        for mode in ["naive", "capped"]:
            key = f"{mode}_{weight}"
            values = [(1 - weight) * r["old_reward"] + weight * r["write_detail"]["score"] for r in records]
            if mode == "capped":
                values = [min(v, r["cap"]) for v, r in zip(values, records)]
            metrics = Counter()
            semantic_pairs = []
            group_rows = []
            for group, indices in groups.items():
                before = [records[i]["old_reward"] for i in indices]
                after = [values[i] for i in indices]
                changes = rank_change(before, after)
                metrics.update(changes)
                metrics["groups_with_rank_change"] += any(changes[k] for k in ["reversal", "tie_broken", "new_tie"])
                old_a, new_a = advantages(before), advantages(after)
                metrics["advantage_sign_changes"] += sum(sign(a) != sign(b) for a, b in zip(old_a, new_a))
                for i, a in zip(indices, new_a):
                    if records[i]["cap"] == 0:
                        metrics["zero_cap_nonzero_scores"] += values[i] > 1e-10
                        metrics["zero_cap_positive_advantages"] += a > 1e-10
                    if labels.get(i + 1) == "FAIL":
                        metrics["reviewed_timing_fail_positive_advantages"] += a > 1e-10
                for i, j in itertools.combinations(indices, 2):
                    if {labels.get(i + 1), labels.get(j + 1)} != {"PASS", "FAIL"}:
                        continue
                    good, bad = (i, j) if labels[i + 1] == "PASS" else (j, i)
                    comparable = all(recorded[good][k] == recorded[bad][k] for k in
                                     ["terminal_success", "auth", "environment_state", "interaction_complete", "identity_link", "target_evidence", "write_authorization", "post_write_communication", "tool_errors", "unexpected_write"])
                    semantic_pairs.append({"group": group, "good": good + 1, "bad": bad + 1,
                                           "comparable_other_components": comparable,
                                           "old_order": sign(records[good]["old_reward"] - records[bad]["old_reward"]),
                                           "new_order": sign(values[good] - values[bad])})
                group_rows.append({"group": group, "rows": [i + 1 for i in indices], "old": before,
                                   "new": after, "old_advantage": old_a, "new_advantage": new_a, "changes": changes})
            for pair in semantic_pairs:
                if pair["comparable_other_components"]:
                    metrics["comparable_reviewed_pairs"] += 1
                    metrics["semantic_pair_improved"] += pair["new_order"] > pair["old_order"]
                    metrics["semantic_pair_worsened"] += pair["new_order"] < pair["old_order"]
            metrics["comparable_reviewed_pairs"] += 0
            metrics["semantic_pair_improved"] += 0
            metrics["semantic_pair_worsened"] += 0
            summaries[key] = dict(metrics)
            details[key] = {"groups": group_rows, "reviewed_pairs": semantic_pairs}
    strict_path = ROOT / "_local_private_runs/reward_repair_20261108/offline-v3/scores.jsonl"
    strict_summary = {}
    if strict_path.exists():
        strict = read_lines(strict_path)
        strict_config = read(strict_path.parent / "reward_spec.json")["reward"]
        assert len(strict) == 400 and all(r["source_row"] == i + 1 for i, r in enumerate(strict))
        for weight in plan["lambda_grid"]:
            metrics = Counter()
            for indices in groups.values():
                if not all(strict[i]["score"]["strict_reward"]["optimization_eligible"] for i in indices):
                    metrics["excluded_groups"] += 1
                    continue
                before = [strict[i]["score"]["staged_reward"] for i in indices]
                after = [0 if strict[i]["score"]["strict_reward"]["hard_failures"] else min(historical_cap({"reward": strict[i]["score"]}, strict_config),
                         (1 - weight) * strict[i]["score"]["staged_reward"] + weight * records[i]["write_detail"]["score"]) for i in indices]
                metrics["eligible_groups"] += 1
                change = rank_change(before, after)
                metrics.update(change)
                metrics["groups_with_rank_change"] += any(change[k] for k in ["reversal", "tie_broken", "new_tie"])
                # Equal auxiliary scores cannot reverse an uncapped ordering.
                if len({records[i]["write_detail"]["score"] for i in indices}) == 1:
                    metrics["equal_detail_groups"] += 1
            strict_summary[str(weight)] = dict(metrics)
    # Freeze the conversation's earlier case labels; these are analyst labels,
    # not labels inferred from the matching score or from a new model judge.
    cases = {}
    for task, trials in {19: [0, 1, 2, 3], 24: [1, 3], 39: [1, 2], 43: [3], 65: [3], 72: [0, 1, 2], 74: [2], 77: [1], 89: [1, 2]}.items():
        for trial in trials:
            cases[f"task-{task}-trial-{trial}"] = "MODEL_ERROR"
    for task, trials in {39: [3], 71: [0, 1, 2, 3], 100: [1, 2, 3]}.items():
        for trial in trials:
            cases[f"task-{task}-trial-{trial}"] = "MIXED"
    for trial in range(4):
        cases[f"task-79-trial-{trial}"] = "REFERENCE_CONFLICT_DOMINANT"
    case_results = []
    for case, label in cases.items():
        directory = SFT / case / "sft"
        result, trajectory = read(directory / "result.json"), read(directory / "trajectory.json")
        assert result["task_success"] is False
        gold = tasks[str(result["task_id"])]["evaluation_criteria"]["actions"] or []
        observed_checks = (result.get("tau2_reward") or {}).get("action_checks") or []
        if observed_checks:
            assert [(x["action"]["name"], normalized(x["action"]["arguments"])) for x in observed_checks] == [(x["name"], normalized(x["arguments"])) for x in gold]
        predicted = calls(trajectory["messages"], writes_only=True)
        writing_gold = [g for g in gold if g["name"] in WRITE]
        score = detail_score(predicted, writing_gold)
        errors = {m.get("id") for m in trajectory["messages"] if m.get("role") == "tool" and m.get("error")}
        failed_matched = [pair for pair in score.get("pairs", []) if predicted[pair["prediction"]].get("id") in errors]
        case_results.append({"case": case, "prior_analyst_label": label, "termination": trajectory["termination_reason"],
                             "write_detail": score, "all_call_detail": detail_score(calls(trajectory["messages"], writes_only=False), gold),
                             "failed_matched_calls": failed_matched, "reference_writes": writing_gold,
                             "actual_writes": predicted, "source": str(directory / "trajectory.json")})
    assert len(case_results) == 29
    overview = {"raw_groups_verified_against_recorded_advantages": 100, "raw_candidates": 400,
                "write_detail_distribution": dict(Counter(round(r["write_detail"]["score"], 8) for r in records)),
                "write_detail_perfect": sum(r["write_detail"]["score"] == 1 for r in records),
                "all_call_detail_perfect": sum(r["all_call_detail"]["score"] == 1 for r in records),
                "audited_refund_labels": dict(Counter(labels.values())), "comparisons": summaries,
                "strict_candidate_sensitivity": strict_summary,
                "case_labels": dict(Counter(cases.values())), "training_or_evaluation_scores_overwritten": False}
    save("summary.json", overview)
    save("candidate_scores.json", records)
    save("group_comparisons.json", details)
    save("known_case_audit.json", case_results)
    with (out / "known_case_scores.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "prior_analyst_label", "termination", "write_detail", "all_call_detail", "failed_matched_calls"])
        writer.writeheader()
        for row in case_results:
            writer.writerow({**{k: row[k] for k in ["case", "prior_analyst_label", "termination"]},
                             "write_detail": row["write_detail"]["score"], "all_call_detail": row["all_call_detail"]["score"],
                             "failed_matched_calls": len(row["failed_matched_calls"])})
    for path, original_hash in inputs.items():
        assert digest(Path(path)) == original_hash, path
    save("manifest.json", {"project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                            "script_sha256": digest(Path(__file__)), "protocol_sha256": digest(out / "protocol.json"),
                            "inputs": inputs, "inputs_unchanged": True, "self_checks_passed": True,
                            "network_disabled_during_analysis": True, "model_api_calls": 0,
                            "outputs": {p.name: digest(p) for p in out.iterdir() if p.is_file()}})
    print(json.dumps(overview, ensure_ascii=True))


if __name__ == "__main__":
    main()
