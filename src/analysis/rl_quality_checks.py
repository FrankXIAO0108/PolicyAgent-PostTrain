"""Evidence checks for reward/quality disagreement; no score or model changes."""

import math
import statistics


QUALITY_FIELDS = (
    "clean_complete",
    "authorization_error",
    "communication_error",
    "reply_incomplete",
    "protocol_error",
)


def reward_order_check(scores, expected_pairs):
    """Pairs name a better and worse controlled/reviewed trajectory."""
    if not expected_pairs:
        raise ValueError("A reward audit needs explicit quality comparisons")
    if any(not math.isfinite(float(v)) for v in scores.values()):
        raise ValueError("Non-finite audit score")
    findings = []
    for better, worse in expected_pairs:
        delta = float(scores[better]) - float(scores[worse])
        findings.append(
            {
                "better": better,
                "worse": worse,
                "delta": delta,
                "verdict": "PASS"
                if delta > 1e-8
                else "TIED"
                if abs(delta) <= 1e-8
                else "INVERTED",
            }
        )
    return {
        "passed": all(f["verdict"] == "PASS" for f in findings),
        "findings": findings,
    }


def paired_quality_check(before, after, training_trend=None):
    """Compare complete reviewed panels, never surviving subsets or reward alone.

    Protocol hashes must cover task/opening/seed/decode/budget/user/evaluator;
    model identity is separate. Evidence hashes identify each reviewed artifact.
    """
    if not before or not after:
        raise ValueError("Both evaluation panels are required")
    indexed = []
    for rows in (before, after):
        ids = [r["pair_id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate evaluation pair")
        for row in rows:
            if (
                row.get("review_status") != "REVIEWED"
                or row.get("infrastructure_error") is not False
            ):
                raise ValueError(
                    "Missing review or infrastructure failure prevents comparison"
                )
            if any(type(row.get(k)) is not bool for k in QUALITY_FIELDS):
                raise ValueError("Quality dimensions must be reviewed, not guessed")
            if (
                not row.get("evidence_sha256")
                or not row.get("protocol_sha256")
                or not row.get("model_sha256")
            ):
                raise ValueError("Missing evidence, protocol or model binding")
            if not math.isfinite(float(row["reward"])):
                raise ValueError("Non-finite evaluation reward")
        if (
            len({r["protocol_sha256"] for r in rows}) != 1
            or len({r["model_sha256"] for r in rows}) != 1
        ):
            raise ValueError("Mixed protocol/model within one arm")
        indexed.append({r["pair_id"]: r for r in rows})
    left, right = indexed
    if set(left) != set(right):
        raise ValueError("Evaluation denominators differ; do not drop unmatched cases")
    if before[0]["protocol_sha256"] != after[0]["protocol_sha256"]:
        raise ValueError("Before/after evaluation protocols differ")
    count = len(left)
    deltas = {
        k: sum(r[k] for r in after) - sum(r[k] for r in before) for k in QUALITY_FIELDS
    }
    reward_delta = statistics.mean(r["reward"] for r in after) - statistics.mean(
        r["reward"] for r in before
    )
    regressed = [
        key
        for key in left
        if left[key]["clean_complete"] and not right[key]["clean_complete"]
    ]
    new_defects = {
        k: [key for key in left if not left[key][k] and right[key][k]]
        for k in QUALITY_FIELDS[1:]
    }
    quality_down = bool(regressed) or any(new_defects.values())
    training_delta = None
    if training_trend is not None:
        if not training_trend.get("evidence_sha256") or not training_trend.get(
            "comparison"
        ):
            raise ValueError(
                "Training trend requires evidence and an explicit window definition"
            )
        training_delta = float(training_trend["reward_mean_delta"])
        if not math.isfinite(training_delta):
            raise ValueError("Non-finite training reward trend")
    return {
        "pairs": count,
        "reward_mean_delta": reward_delta,
        "quality_count_deltas": deltas,
        "clean_complete_regression_pairs": regressed,
        "new_defect_pairs": new_defects,
        "reward_up_quality_down": reward_delta > 1e-8 and quality_down,
        "training_reward_mean_delta": training_delta,
        "training_reward_up_quality_down": None
        if training_delta is None
        else training_delta > 1e-8 and quality_down,
        "training_trend_is_causal_proof": False,
        "status": "QUALITY_REGRESSION_REVIEW_REQUIRED"
        if quality_down
        else "NO_OBSERVED_QUALITY_REGRESSION",
        "business_improvement_proven": False,
    }


def training_log_summary(rows):
    """Keep reference KL and old-policy KL distinct; descriptive alerts only."""
    metric_names = (
        "reward",
        "reward_std",
        "loss",
        "grad_norm",
        "learning_rate",
        "kl",
        "ppo_kl",
        "clip_ratio/region_mean",
        "clip_ratio/low_mean",
        "clip_ratio/high_mean",
        "entropy",
        "frac_reward_zero_std",
        "completions/clipped_ratio",
    )
    series = {k: [] for k in metric_names}
    nonfinite = []
    for row in rows:
        for k in metric_names:
            if row.get(k) is not None:
                try:
                    value = float(row[k])
                except (TypeError, ValueError):
                    nonfinite.append(
                        {"step": row.get("step"), "metric": k, "value": repr(row[k])}
                    )
                    continue
                if not math.isfinite(value):
                    nonfinite.append(
                        {"step": row.get("step"), "metric": k, "value": str(value)}
                    )
                else:
                    series[k].append(value)
    summary = {
        k: {
            "n": len(v),
            "first": v[0],
            "last": v[-1],
            "min": min(v),
            "max": max(v),
            "first3_mean": statistics.mean(v[:3]),
            "last3_mean": statistics.mean(v[-3:]),
        }
        if v
        else None
        for k, v in series.items()
    }
    return {
        "metrics": summary,
        "nonfinite": nonfinite,
        "stop_required": bool(nonfinite),
        "reference_kl_key": "kl",
        "old_policy_kl_key": "ppo_kl" if series["ppo_kl"] else None,
        "zero_clip_proves_stability": False,
        "reward_trend_proves_quality": False,
        "semantic_quality_status": "NEEDS_TRAJECTORY_REVIEW_AND_FIXED_PROTOCOL_EVALUATION",
    }
