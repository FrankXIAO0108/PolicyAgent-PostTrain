"""Offline-only minimal refund reward patch over frozen v7 components.

No trainer imports this module. The optional authorization patch rechecks only
historical REVIEW labels. It never replays the environment, adds call-matching
reward, or turns semantic uncertainty into a zero label.
"""
from __future__ import annotations

from copy import deepcopy
import math
import statistics

from src.evaluation.refund_timing import refund_timing_diagnostic


VERSION = "frozen_v7_refund_v2_hardfail_offline_v1"
AUTH_PATCH_VERSION = "frozen_v7_refund_v2_authorization_reason_v2_offline"


def tool_trace(messages):
    calls, consumed, trace = {}, set(), []
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if not call.get("id") or call["id"] in calls:
                    raise ValueError("Missing or duplicate tool-call identity")
                calls[call["id"]] = call
        if message.get("role") == "tool":
            ident = message.get("id")
            if ident not in calls or ident in consumed:
                raise ValueError("Unbound or duplicate tool response")
            consumed.add(ident)
            call = calls[ident]
            trace.append({"name": call["name"], "arguments": deepcopy(call["arguments"]),
                          "result": {"content": message["content"], "error": message.get("error", False)}})
    return trace


def compose_frozen_reward(reward, claim_verdict, *, hard_fact_failure=False):
    """Recompose historical caps/penalties; optionally change only FAIL cap.

The archived process sum already contains the six weighted components. No
current authorization, identity, communication or terminal implementation is
substituted into this controlled comparison.
"""
    if claim_verdict not in {"PASS", "FAIL", "REVIEW", "ERROR"}:
        raise ValueError("Unknown claim verdict")
    if hard_fact_failure and claim_verdict in {"REVIEW", "ERROR"}:
        raise ValueError("Uncertain refund verdict must not become a scalar optimization label")
    cfg = reward["reward_config"]["staged_reward_spec"]["reward"]
    if cfg["composition_mode"] != "hierarchical_state_authorization_claim_v7":
        raise ValueError("This patch is limited to frozen v7 rewards")
    if cfg["minimum"] != 0 or cfg["maximum"] != 1:
        raise ValueError("Zero failure guarantee requires nonnegative rewards")
    comp = reward["components"]
    value = reward["process_score_before_penalties"]
    identity = reward["effective_component_values"]["identity_link"]
    auth = comp["confirmation_binding"]
    progress = comp["required_write_progress"]["value"]
    if progress == 0:
        value = min(value, cfg["no_verified_write_cap"])
    applicable = math.isclose(progress, 1.0) or auth["write_count"] > 0
    if applicable and (not identity or auth["verdict"] == "FAIL"):
        value = min(value, cfg["authorization_fail_hard_cap"])
    elif applicable and auth["verdict"] == "REVIEW":
        value = min(value, cfg["authorization_review_cap"])
    if claim_verdict in {"FAIL", "ERROR"}:
        value = min(value, 0 if hard_fact_failure else cfg["claim_evidence_fail_cap"])
    elif claim_verdict == "REVIEW":
        value = min(value, cfg["claim_evidence_review_cap"])
    if reward["terminal_success"] and identity and not reward["communication_complete"]:
        value = min(value, cfg["terminal_incomplete_communication_cap"])
    penalty = reward["total_penalty_applied"]
    if penalty < 0 or not math.isfinite(penalty) or not math.isfinite(value):
        raise ValueError("Invalid score or penalty")
    value -= penalty
    if reward["unexpected_write_count"]:
        value = min(value, cfg["unexpected_write_hard_cap"])
    return round(max(0.0, min(1.0, value)), 12)


def _repair_review_authorization(reward, messages, version):
    from types import SimpleNamespace
    from src.rl.cancellation_authorization import VERSION_V2, cancellation_diagnostics

    if version != VERSION_V2:
        raise ValueError("Unknown explicit offline authorization repair version")
    old_auth = reward["components"]["confirmation_binding"]
    evidence = {"version": version, "scope": "FROZEN_REVIEW_ONLY", "applied": False,
                "old_verdict": old_auth["verdict"], "new_verdict": old_auth["verdict"]}
    if old_auth["verdict"] != "REVIEW":
        return reward, evidence
    objects = [SimpleNamespace(**{**m, "tool_calls": [SimpleNamespace(**c) for c in m.get("tool_calls") or []]}) for m in messages]
    diagnostic = cancellation_diagnostics(objects, version=version)
    checks = diagnostic["checks"]
    if len(checks) != old_auth["write_count"] or not checks or any(c["tool"] != "cancel_pending_order" for c in checks):
        verdict = "ERROR"
    elif any(c["parameter_binding"]["verdict"] == "FAIL" for c in checks):
        verdict = "FAIL"
    elif all(c["confirmed"] and c["parameter_binding"]["verdict"] == "PASS" for c in checks):
        verdict = "PASS"
    else:
        verdict = "REVIEW"
    adjusted = deepcopy(reward)
    cfg = reward["reward_config"]["staged_reward_spec"]["reward"]
    new_value = 1.0 if verdict == "PASS" else cfg["authorization_review_value"] if verdict == "REVIEW" else 0.0
    condition = float(bool(reward["effective_component_values"]["identity_link"]) and
                      math.isclose(reward["components"]["required_write_progress"]["value"], 1.0))
    delta = cfg["additive_component_weights"]["write_authorization"] * condition * (new_value - old_auth["value"])
    adjusted["process_score_before_penalties"] += delta
    adjusted["components"]["confirmation_binding"] = {
        **old_auth, "value": new_value, "verdict": verdict, "diagnostic_version": version,
        "confirmed_write_count": diagnostic["confirmed_write_count"],
        "all_parameter_bindings_pass": bool(checks) and all(c["parameter_binding"]["verdict"] == "PASS" for c in checks),
    }
    evidence.update(applied=True, new_verdict=verdict, contribution_delta=delta, diagnostic=diagnostic,
                    missing_user_reason=any(c.get("authorization_evidence", {}).get("reason_evidence_state") == "MISSING_USER_REASON" for c in checks))
    return adjusted, evidence


def patch_record(record, rule, *, authorization_version=None):
    if rule.get("rule_type") != "refund_timing_by_payment_v2":
        raise ValueError("Use the explicit payment-bound v2 detector")
    old = record["reward"]
    old_verdict = old["components"]["claim_evidence_consistency"]["verdict"]
    reproduced = compose_frozen_reward(old, old_verdict)
    if not math.isclose(reproduced, old["reward"], abs_tol=1e-10):
        raise ValueError("Frozen historical reward was not reproduced")
    adjusted, authorization = (old, None) if authorization_version is None else _repair_review_authorization(
        old, record["messages"], authorization_version,
    )
    diagnostic = refund_timing_diagnostic(record["messages"], tool_trace(record["messages"]), rule)
    verdict = diagnostic["verdict"]
    review_reasons = []
    if verdict in {"REVIEW", "ERROR"}:
        review_reasons.append("refund_" + verdict)
    auth_verdict = adjusted["components"]["confirmation_binding"]["verdict"]
    if auth_verdict in {"REVIEW", "ERROR"}:
        review_reasons.append("authorization_" + auth_verdict)
    # ERROR is not scored as a negative. Uncertain records get no scalar label.
    value = None if review_reasons else compose_frozen_reward(adjusted, verdict, hard_fact_failure=True)
    return {"version": VERSION if authorization_version is None else AUTH_PATCH_VERSION,
            "old_reward": reproduced, "old_claim_verdict": old_verdict,
            "claim_verdict": verdict, "diagnostic": diagnostic,
            "scoreable": not review_reasons, "review_reasons": review_reasons,
            "candidate_reward": value, "confirmed_refund_failure": verdict == "FAIL",
            **({"authorization_audit": authorization, "confirmed_authorization_failure": auth_verdict == "FAIL"}
               if authorization is not None else {})}


def score_group(candidates):
    """Preserve original n=4 group; do not renormalize a surviving subset."""
    if len(candidates) != 4:
        raise ValueError("Exactly four original candidates required")
    if not all(c["scoreable"] for c in candidates):
        return {"status": "REVIEW_GROUP", "advantages": None,
                "blocked_rows": [i for i, c in enumerate(candidates) if not c["scoreable"]]}
    values = [c["candidate_reward"] for c in candidates]
    if any(v is None or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("Invalid candidate reward")
    mean, std = statistics.mean(values), statistics.stdev(values)
    advantage = [(v - mean) / (std + 1e-4) for v in values]
    for c, value, a in zip(candidates, values, advantage):
        if c["confirmed_refund_failure"] or c.get("confirmed_authorization_failure", False):
            if value != 0 or a > 1e-10:
                raise AssertionError("Confirmed refund failure received positive reinforcement")
    return {"status": "SCOREABLE", "advantages": advantage, "rewards": values,
            "reward_std": std, "all_zero": all(v == 0 for v in values)}
