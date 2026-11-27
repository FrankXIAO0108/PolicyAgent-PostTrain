"""Offline n=4 diversity/reward diagnostics. No automatic temperature selection."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def actor_views(messages):
    """Ignore request IDs, timestamps and user/tool text, retaining model actions."""
    actor, business = [], []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = {"unparsed_arguments": arguments}
            action = {"name": function.get("name"), "arguments": arguments}
            calls.append(action)
            if action["name"] != "respond_to_user":
                business.append(action)
        actor.append({"content": message.get("content") or "", "calls": calls})
    return actor, business


def analyze_group(raw, group, reviews=None):
    if (
        len(raw) != 4
        or len(group["diagnostics"]) != 4
        or len(group["completions"]) != 4
    ):
        raise ValueError("Exactly four bound candidates are required")
    if group.get("status") != "COMPLETED":
        raise ValueError("Incomplete group cannot be compared")
    indices = [d["raw_row_index"] for d in group["diagnostics"]]
    if sorted(indices) != list(range(4)):
        raise ValueError("Missing or duplicated raw-row binding")
    if len({(str(r["task_id"]), r["user_seed"]) for r in raw}) != 1:
        raise ValueError("A group must share task and user seed")
    by_review = {} if reviews is None else {r["candidate_index"]: r for r in reviews}
    if reviews is not None and (len(reviews) != 4 or set(by_review) != set(range(4))):
        raise ValueError("Review must cover all four candidates")
    observations = []
    for i, (diagnostic, completion) in enumerate(
        zip(group["diagnostics"], group["completions"], strict=True)
    ):
        if diagnostic["candidate_index"] != i:
            raise ValueError("Candidate order is not bound")
        row = raw[diagnostic["raw_row_index"]]
        reward = float(row["reward"]["reward"])
        if not math.isfinite(reward):
            raise ValueError("Non-finite reward")
        if reward != float(group["rewards_observational_only"][i]):
            raise ValueError("Reward differs between group and raw evidence")
        actor, business = actor_views(completion)
        flags = set(diagnostic.get("stop_flags", diagnostic.get("flags", [])))
        protocol_error = "PARSE_OR_PROTOCOL_ERROR" in flags
        transport_complete = diagnostic.get("trajectory_transport_complete") is True
        normal_end = (
            transport_complete
            and not protocol_error
            and diagnostic.get("stop_reason") == "USER_STOP_AND_MODEL_EOS"
            and row["reward"].get("user_stopped") is True
        )
        terminal = row["reward"].get("terminal_success")
        if terminal is None:
            env = row["reward"].get("tau2", {}).get("environment") or {}
            terminal = None if env.get("reward") is None else env["reward"] == 1
        review = by_review.get(i)
        quality = None
        if review is not None:
            if review.get("evidence_sha256") != fingerprint(
                {"raw": row, "completion": completion}
            ):
                raise ValueError("Review evidence hash mismatch")
            quality = review["quality"]
            if quality not in {"CLEAN_COMPLETE", "PARTIAL", "VALID_FAILURE", "REVIEW"}:
                raise ValueError("Unknown reviewed quality")
            if not review.get("reason"):
                raise ValueError("Review needs an evidence-based reason")
            if quality == "CLEAN_COMPLETE" and not (normal_end and terminal is True):
                raise ValueError(
                    "Clean completion contradicts termination/outcome evidence"
                )
        observations.append(
            {
                "candidate_index": i,
                "evidence_sha256": fingerprint({"raw": row, "completion": completion}),
                "reward": reward,
                "transport_complete": transport_complete,
                "protocol_error": protocol_error,
                "normal_end": normal_end,
                "evaluator_success": terminal,
                "quality": quality,
                "reward_optimization_eligible": (row['reward'].get('strict_reward') or {}).get('optimization_eligible', True),
                "tool_errors": row["reward"].get("tool_error_count"),
                "model_tokens": diagnostic.get("model_tokens_retained"),
                "actor_hash": fingerprint(actor),
                "business_path_hash": fingerprint([a["name"] for a in business]),
                "business_arguments_hash": fingerprint(business),
                "has_business_action": bool(business),
            }
        )
    # Invalid/incomplete transport cannot count as useful diversity.
    valid = [
        o for o in observations if o["transport_complete"] and not o["protocol_error"]
    ]
    rewards = [o["reward"] for o in observations]
    all_transport = all(o["transport_complete"] for o in observations)
    quality_rank = {"CLEAN_COMPLETE": 2, "PARTIAL": 1, "VALID_FAILURE": 0}
    comparisons = []
    for a, b in itertools.combinations(observations, 2):
        qa, qb = quality_rank.get(a["quality"]), quality_rank.get(b["quality"])
        if qa is None or qb is None or qa == qb:
            continue
        better, worse = (a, b) if qa > qb else (b, a)
        delta = better["reward"] - worse["reward"]
        comparisons.append(
            {
                "preferred": better["candidate_index"],
                "disfavored": worse["candidate_index"],
                "relation": "correct"
                if delta > 1e-8
                else "inverted"
                if delta < -1e-8
                else "tied",
            }
        )
    counts = Counter(c["relation"] for c in comparisons)
    reviewed = reviews is not None and all(
        o["quality"] != "REVIEW" for o in observations
    )
    discriminative = (
        reviewed
        and all_transport
        and not any(o["protocol_error"] for o in observations)
        and all(o['reward_optimization_eligible'] for o in observations)
        and any(o["quality"] == "CLEAN_COMPLETE" for o in observations)
        and bool(comparisons)
        and not counts["inverted"]
        and not counts["tied"]
    )
    return {
        "expected_candidates": 4,
        "candidates": observations,
        "valid_candidate_count": len(valid),
        "transport_invalid_count": 4
        - len([o for o in observations if o["transport_complete"]]),
        "protocol_error_count": sum(o["protocol_error"] for o in observations),
        "normal_end_count": sum(o["normal_end"] for o in observations),
        "evaluator_success_count": sum(
            o["evaluator_success"] is True for o in observations
        ),
        "unknown_outcome_count": sum(
            o["evaluator_success"] is None for o in observations
        ),
        "clean_complete_count": sum(
            o["quality"] == "CLEAN_COMPLETE" for o in observations
        )
        if reviewed
        else None,
        "actor_unique_count": len({o["actor_hash"] for o in valid}),
        "actor_exact_duplicate_excess": len(valid)
        - len({o["actor_hash"] for o in valid}),
        "nonempty_business_paths": len(
            {o["business_path_hash"] for o in valid if o["has_business_action"]}
        ),
        "nonempty_argument_paths": len(
            {o["business_arguments_hash"] for o in valid if o["has_business_action"]}
        ),
        "reward_unique_count": len(set(rewards)),
        "reward_std": statistics.stdev(rewards),
        "zero_advantage_group": statistics.stdev(rewards) <= 1e-12,
        "review_status": "COMPLETE" if reviewed else "PENDING",
        "quality_reward_comparisons": comparisons,
        "quality_reward_counts": dict(counts),
        "useful_discriminative_group": discriminative,
        "temperature_selection": "NOT_PERFORMED",
        "entropy_collapse_claim": "NOT_MEASURED; text/path diversity is not policy entropy",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--reviews", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(
        (args.run_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    if (
        manifest.get("status") != "COMPLETED"
        or manifest.get("optimization_enabled") is not False
        or manifest.get("backward_called") is not False
    ):
        raise ValueError("Only completed no-update sampling runs may enter comparison")
    for name in ["raw_rollouts.jsonl", "sampling_groups.jsonl"]:
        actual = hashlib.sha256((args.run_dir / name).read_bytes()).hexdigest().upper()
        if actual != manifest["artifacts"][name]["sha256"].upper():
            raise ValueError("Frozen artifact hash mismatch: " + name)
    raw = [
        json.loads(s)
        for s in (args.run_dir / "raw_rollouts.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    groups = [
        json.loads(s)
        for s in (args.run_dir / "sampling_groups.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    if len(groups) != 1:
        raise ValueError("One fresh n4 group per process required")
    reviews = (
        json.loads(args.reviews.read_text(encoding="utf-8")) if args.reviews else None
    )
    report = analyze_group(raw, groups[0], reviews)
    report["decode_contract"] = manifest["decode_contract"]
    report["starting_model_sha256"] = manifest["starting_model_sha256"]
    report["run_manifest_sha256"] = hashlib.sha256(
        (args.run_dir / "run_manifest.json").read_bytes()
    ).hexdigest()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
