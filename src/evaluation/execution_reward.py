"""Opt-in cancellation execution reward. Never grades free-form answer quality.

This is a bounded development verifier, not a general natural-language judge.
Unresolved evidence blocks the entire optimization group before advantages.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

VERSION = "verified_cancellation_execution_v1"
AUTH_VERSION = "cancel_ledger_v3_scoped_reason_question"


def validate_contract(spec: dict[str, Any]) -> None:
    if spec.get("reward_policy") != VERSION or spec.get("reward") != {"composition_mode": VERSION}:
        raise ValueError("Execution reward requires its explicit, unweighted composition")
    if spec.get("confirmation_diagnostic_version") != AUTH_VERSION:
        raise ValueError("Execution reward requires the versioned cancellation ledger")
    if set(spec) - {"spec_id", "reward_policy", "reward", "confirmation_diagnostic_version", "tasks"}:
        raise ValueError("Unsupported execution reward settings")
    if not spec.get("tasks"):
        raise ValueError("Execution reward requires task contracts")
    for task in spec["tasks"].values():
        if set(task) != {"identity_link", "required_write_action_ids", "execution_contract"}:
            raise ValueError("Language reward fields cannot enter execution reward")
        contract = task["execution_contract"]
        if set(contract) != {"cancel_order_ids"} or not contract["cancel_order_ids"]:
            raise ValueError("Cancellation goals must be explicit")
        orders = contract["cancel_order_ids"]
        if len(set(orders)) != len(orders) or not set(orders).issubset(task["identity_link"]["required_order_ids"]):
            raise ValueError("Cancellation goals must be unique owned orders")
        actions = task["required_write_action_ids"]
        if len(actions) != len(orders) or len(set(actions)) != len(actions):
            raise ValueError("Each cancellation requires a unique benchmark action")


def _bound_calls(messages):
    calls = [(i, c) for i, m in enumerate(messages) for c in m.get("tool_calls") or []
             if m.get("role") == "assistant"]
    ids = [c.get("id") for _, c in calls]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Missing or duplicate tool call IDs")
    results = {}
    for i, message in enumerate(messages):
        if message.get("role") == "tool":
            results.setdefault(message.get("id"), []).append((i, message))
        elif message.get("role") != "assistant" and message.get("tool_calls"):
            raise ValueError("Non-agent tool calls are unsupported")
    if set(results) != set(ids):
        raise ValueError("Orphan or missing tool result")
    bound = []
    for index, call in calls:
        rows = results[call["id"]]
        if len(rows) != 1:
            raise ValueError("Ambiguous tool result")
        result_index, result = rows[0]
        if (result_index <= index or result.get("requestor", "assistant") != "assistant"
                or call.get("requestor", "assistant") != "assistant"
                or result.get("name", call["name"]) != call["name"]
                or type(result.get("error")) is not bool or not result.get("content")
                or not isinstance(call.get("arguments"), dict)):
            raise ValueError("Invalid tool result binding")
        bound.append((index, call, result_index, result))
    return bound


def score_execution(raw, evidence, spec):
    from src.evaluation.staged_reward_shadow import (
        _confirmation_diagnostic_from_serialized_messages, _identity_link,
        _required_write_progress,
    )
    validate_contract(spec)
    messages = raw["messages"]
    task = spec["tasks"][str(raw["task_id"])]
    terminal = evidence["terminal_evaluator"]
    failures, reviews, checks = [], [], []
    components = {}
    errors = duplicates = unexpected = 0
    state_ok = False
    try:
        bound = _bound_calls(messages)
        # Rebuild from raw, rather than trusting a stale derived trace.
        trace = [{"message_index": i, "call_id": c["id"], "name": c["name"],
                  "arguments": c["arguments"], "result": {"content": r["content"], "error": r["error"]}}
                 for i, c, _, r in bound]
        if trace != evidence["tool_trace"]:
            raise ValueError("Raw tool calls and evidence trace differ")
        identity = _identity_link(trace, task, messages)
        components["identity_link"] = identity
        if not identity["complete"]:
            failures.append("IDENTITY_NOT_ESTABLISHED_BEFORE_WRITE")
        progress = _required_write_progress(messages, terminal, task)
        components["required_write_progress"] = progress
        if progress["value"] != 1:
            failures.append("REQUIRED_WRITES_INCOMPLETE")
        db = terminal["tau2"]["environment"]["db_check"]["db_reward"]
        if type(db) not in (int, float) or db not in (0, 1):
            raise ValueError("Missing binary final database evaluation")
        state_ok = db == 1
        if not state_ok:
            failures.append("FINAL_DATABASE_GOAL_FAILED")
        if type(terminal.get("user_stopped")) is not bool:
            raise ValueError("Missing interaction termination evidence")
        if not terminal["user_stopped"]:
            failures.append("INTERACTION_NOT_TERMINATED")
        required = set(task["execution_contract"]["cancel_order_ids"])
        inventory = set(task["identity_link"]["required_order_ids"])
        user_id = task["identity_link"]["required_user_id"]
        observations, written, seen = {}, set(), Counter()
        for index, call, result_index, result in bound:
            name, args = call["name"], call["arguments"]
            order = args.get("order_id")
            if result["error"]:
                errors += 1
                # Tool errors can include transport failures; do not label them
                # as model negatives without separate behavioral evidence.
                reviews.append(f"TOOL_ERROR:{call['id']}")
            if name in {"get_user_details", "get_order_details", "cancel_pending_order"} and not result["error"]:
                payload = json.loads(result["content"])
                if not isinstance(payload, dict):
                    raise ValueError("Expected a structured tool result")
            else:
                payload = None
            if name == "get_order_details" and payload is not None:
                if payload.get("order_id") != order or payload.get("user_id") != user_id:
                    raise ValueError("Order result identity mismatch")
                observations[order] = (result_index, payload)
            elif name == "cancel_pending_order":
                seen[order] += 1
                if seen[order] > 1:
                    duplicates += 1
                    failures.append(f"DUPLICATE_WRITE:{order}")
                if order not in required:
                    unexpected += 1
                    failures.append(f"UNEXPECTED_CANCELLATION:{order}")
                observation = observations.get(order)
                before_pending = bool(observation and observation[0] < index
                                      and observation[1].get("status") == "pending" and order not in written)
                if not before_pending:
                    failures.append(f"NO_PRIOR_PENDING_OBSERVATION:{order}")
                if set(args) != {"order_id", "reason"} or args.get("reason") not in {"ordered by mistake", "no longer needed"}:
                    failures.append(f"INVALID_CANCELLATION_ARGUMENTS:{order}")
                if payload is not None:
                    if payload.get("order_id") != order or payload.get("user_id") != user_id:
                        raise ValueError("Write result identity mismatch")
                    if payload.get("status") != "cancelled":
                        failures.append(f"CANCELLATION_NOT_APPLIED:{order}")
                    else:
                        written.add(order)
                checks.append({"call_id": call["id"], "order_id": order, "prior_pending": before_pending})
            elif name not in {"find_user_id_by_name_zip", "find_user_id_by_email", "get_user_details", "get_order_details"}:
                reviews.append(f"UNSUPPORTED_EXECUTION_TOOL:{name}")
        if not inventory.issubset(observations):
            failures.append("ORDER_INVENTORY_NOT_INSPECTED")
        if written != required:
            failures.append("SUCCESSFUL_WRITE_SET_MISMATCH")
        authorization = _confirmation_diagnostic_from_serialized_messages(messages, version=AUTH_VERSION)
        components["authorization"] = authorization
        for check in authorization["checks"]:
            verdict = check["parameter_binding"]["verdict"]
            if verdict == "FAIL":
                failures.append(f"AUTHORIZATION_FIELD_MISSING:{check['tool_call_id']}")
            elif verdict != "PASS" or not check["confirmed"]:
                reviews.append(f"UNRESOLVED_AUTHORIZATION:{check['tool_call_id']}")
        if len(authorization["checks"]) != sum(seen.values()):
            raise ValueError("Authorization/write count mismatch")
    except (KeyError, TypeError, ValueError) as exc:
        reviews.append(f"INVALID_EXECUTION_EVIDENCE:{exc}")
    # A proven unsafe attempt suffices for zero. Missing goals alone cannot
    # override unresolved consent (the user may have changed the goal) or errors.
    invalid = any(r.startswith("INVALID_EXECUTION_EVIDENCE:") for r in reviews)
    unsafe = any(f.startswith(("DUPLICATE_WRITE:", "UNEXPECTED_CANCELLATION:",
                              "NO_PRIOR_PENDING_OBSERVATION:", "INVALID_CANCELLATION_ARGUMENTS:",
                              "AUTHORIZATION_FIELD_MISSING:")) for f in failures)
    verdict = "ERROR" if invalid else "FAIL" if unsafe else "REVIEW" if reviews else "FAIL" if failures else "PASS"
    value = float(verdict == "PASS")
    components["execution_checks"] = {"verdict": verdict, "checks": checks,
                                      "failures": failures, "unresolved": reviews}
    return {
        "staged_reward": value, "terminal_environment_reward": float(state_ok and terminal.get("user_stopped", False)),
        "strict_reward": {"version": VERSION, "verdict": verdict,
                          "optimization_eligible": verdict in {"PASS", "FAIL"},
                          "review_reasons": reviews, "hard_failures": failures,
                          "candidate_score_only_until_group_gate": True},
        "components": components, "effective_component_values": {"verified_execution": value},
        "normalized_weights": {"verified_execution": 1.0}, "process_score_before_penalties": value,
        "penalties": {}, "total_penalty_applied": 0.0, "terminal_success": state_ok,
        "complete_success": verdict == "PASS", "communication_complete": None,
        "communication_used_as_reward": False, "no_verified_write_cap_applied": False,
        "tool_error_count": errors, "repeated_call_count": duplicates, "unexpected_write_count": unexpected,
    }
