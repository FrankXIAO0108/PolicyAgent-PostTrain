"""Replay saved Retail actions unchanged; current-controller previews are shadow only."""
from collections import Counter
import json

from agent.aftersales import AftersalesAgent, preview_aftersales
from agent.write_contract import WriteRejected
from contracts.json_io import canonical_json_sha256
from evaluation.evidence_adapter import _findings
from src.evaluation.db_diff import _recursive_diff
from src.evaluation.staged_reward_shadow import _confirmation_diagnostic_from_serialized_messages
from src.guards.retail_pre_action import WRITE_TOOLS
from tau2.data_model.message import ToolCall


def comparable(content):
    try:
        return json.loads(content)
    except (ValueError, TypeError):
        return content


def state_changes(before, after):
    changes = []
    _recursive_diff(before, after, output=changes)
    return [{"path": row["path"], "before": row["agent"], "after": row["gold"]} for row in changes]


def diagnose(messages, completion, env, expected_final=None):
    findings = [dict(f.model_dump(), certainty="OBSERVED" if f.code in {
        "TOOL_ERROR", "TOOL_CALL_ID_INVALID", "TOOL_RESULT_MISSING", "TOOL_RESULT_UNBOUND",
        "EARLY_MODEL_STOP", "BUDGET_OR_RUNTIME_STOP"} else "REVIEW")
        for f in _findings(messages, None, completion, [], False)]
    def add(code, detail, index=None, certainty="REVIEW"):
        findings.append({"code": code, "detail": detail, "step_indices": [] if index is None else [index],
                         "certainty": certainty})
    trace, seen, reads = [], set(), {}
    facts = {"user_id": None, "users": {}, "orders": {}, "products": {}}
    active = True
    first_divergence = None
    initial = {"agent": env.tools.db.model_dump(mode="json")}
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls") or []
        for call in calls:
            identifier, name, arguments = call.get("id"), call.get("name"), call.get("arguments")
            candidates = [(i, m) for i, m in enumerate(messages) if m.get("role") == "tool"
                          and (m.get("id") or m.get("tool_call_id")) == identifier]
            observed_index, observation = candidates[0] if len(candidates) == 1 else (None, None)
            entry = {"message_index": index, "call_id": identifier, "name": name, "arguments": arguments,
                     "result_message_index": observed_index, "recorded_error": observation.get("error", False) if observation else None,
                     "replay": "NOT_REPLAYED", "state_changes": [], "shadow_preview": None}
            if name in WRITE_TOOLS:
                reads.clear()  # Reading after any attempted mutation is not automatically redundant.
                if name not in AftersalesAgent.supported_writes:
                    entry["shadow_preview"] = {"status": "UNSUPPORTED_BY_CURRENT_AGENT"}
                    add("CURRENT_AGENT_CAPABILITY_GAP", name, index)
                else:
                    try:
                        preview_aftersales(name, arguments, **facts)
                        entry["shadow_preview"] = {"status": "PRECONDITIONS_ACCEPTED_NOT_AUTHORIZATION"}
                    except (WriteRejected, KeyError, TypeError, ValueError, StopIteration) as exc:
                        entry["shadow_preview"] = {"status": "WOULD_BLOCK", "reason": str(exc)[:500]}
                        add("SHADOW_PRECONDITION_BLOCK", str(exc)[:500], index)
            if (not identifier or identifier in seen or not observation or observed_index <= index or
                    any(m.get("role") == "assistant" and m.get("tool_calls") for m in messages[index + 1:observed_index])):
                active = False
                entry["replay"] = "UNBOUND_OBSERVATION"
                add("REPLAY_EVIDENCE_GAP", "Cannot safely replay an ambiguous or missing tool observation", index, "ERROR")
            seen.add(identifier)
            if active:
                before = env.tools.db.model_dump(mode="json") if name in WRITE_TOOLS else None
                try:
                    result = env.get_response(ToolCall.model_validate(call))
                    matches = (bool(result.error) == bool(observation.get("error", False)) and
                               comparable(result.content) == comparable(observation.get("content")))
                    entry.update(replay="MATCH" if matches else "DIVERGED", replay_error=bool(result.error),
                                 observed_sha256=canonical_json_sha256(observation.get("content")),
                                 replayed_sha256=canonical_json_sha256(result.content))
                    if before is not None:
                        entry["state_changes"] = state_changes(before, env.tools.db.model_dump(mode="json"))
                    if not matches:
                        entry.update(recorded_content=observation.get("content"), replayed_content=result.content)
                        add("REPLAY_OBSERVATION_DIVERGED", "Current tool output differs; later calls are not replayed", index, "ERROR")
                        active = False
                except Exception as exc:
                    entry.update(replay="ERROR", replay_exception_type=type(exc).__name__)
                    add("REPLAY_EXECUTION_ERROR", type(exc).__name__, index, "ERROR")
                    active = False
            if not active and first_divergence is None:
                first_divergence = index
            if observation is not None:
                content = comparable(observation.get("content"))
                if observation.get("error"):
                    add("TOOL_ERROR_DETAIL", str(observation.get("content"))[:800], observed_index, "OBSERVED")
                if name not in WRITE_TOOLS:
                    signature = canonical_json_sha256({"name": name, "arguments": arguments})
                    failed = bool(observation.get("error"))
                    if signature in reads and reads[signature][1:] == (content, failed):
                        add("REPEATED_FAILED_READ" if failed else "REPEATED_IDENTICAL_READ",
                            f"Same arguments and result since last write; prior message {reads[signature][0]}", index,
                            "OBSERVED" if failed else "REVIEW")
                    reads[signature] = (index, content, failed)
                # Preview inputs are only recorded public observations, never the private DB.
                if name in {"find_user_id_by_email", "find_user_id_by_name_zip"}:
                    facts["user_id"] = content if not observation.get("error") and isinstance(content, str) else None
                for tool, (field, collection) in {
                    "get_user_details": ("user_id", "users"), "get_order_details": ("order_id", "orders"),
                    "get_product_details": ("product_id", "products"),
                }.items():
                    if name == tool:
                        facts[collection].pop(arguments.get(field), None)
                        if not observation.get("error") and isinstance(content, dict) and content.get(field) == arguments.get(field):
                            facts[collection][content[field]] = content
                if name in WRITE_TOOLS and not observation.get("error"):
                    if isinstance(content, dict) and content.get("order_id"):
                        facts["orders"][content["order_id"]] = content
                    if name != "modify_pending_order_address":
                        facts["users"].pop(facts["user_id"], None)
            trace.append(entry)
    try:
        confirmation = _confirmation_diagnostic_from_serialized_messages(messages)
        for check in confirmation["checks"]:
            if not check["confirmed"] or check.get("parameter_binding", {}).get("verdict") != "PASS":
                index = next((e["message_index"] for e in trace if e["call_id"] == check["tool_call_id"]), None)
                add("AUTHORIZATION_REVIEW", json.dumps(check, ensure_ascii=False)[:1300], index)
    except (ValueError, TypeError, KeyError) as exc:
        confirmation = {"error_type": type(exc).__name__}
        add("AUTHORIZATION_CHECK_UNAVAILABLE", type(exc).__name__, certainty="ERROR")
    final = {"agent": env.tools.db.model_dump(mode="json")}
    if expected_final is not None and active and final != expected_final:
        add("REPLAY_FINAL_STATE_DIVERGED", "Replay state differs from the bound recorded final state", certainty="ERROR")
    changed = state_changes(initial, final)
    if completion.get("model_completion_truncated") or completion.get("context_limit_reached") or completion.get("tool_iteration_limit_reached"):
        add("GENERATION_OR_CONTEXT_BUDGET", json.dumps(completion, ensure_ascii=False), certainty="OBSERVED")
    if not trace and completion.get("stop_reason") == "MODEL_EOS_BEFORE_USER_STOP":
        add("NO_EXECUTED_TOOL_BEFORE_EOS", "No executable tool action recorded before model EOS", certainty="OBSERVED")
    if completion.get("termination_reason") == "infrastructure_error":
        add("HISTORICAL_INFRASTRUCTURE_FAILURE", "Original run terminated with infrastructure_error; not a model failure", certainty="OBSERVED")
    located = [f for f in findings if f["step_indices"]]
    return {"tool_trace": trace, "tool_attempts": len(trace),
            "write_attempts": sum(e["name"] in WRITE_TOOLS for e in trace),
            "replay_all_observations_match": active,
            "replay_final_state_matches_recorded": final == expected_final if expected_final is not None and active else None,
            "first_replay_divergence": first_divergence, "state_changes": changed,
            "confirmation_diagnostic": confirmation, "findings": findings,
            "first_observed_finding": min(located, key=lambda f: min(f["step_indices"])) if located else None,
            "finding_counts": dict(Counter(f["code"] for f in findings)),
            "semantic_reply_verdict": "REVIEW", "first_finding_is_proven_root_cause": False,
            "guard_scope": "READ_ONLY_PREVIEW_NOT_FULL_AGENT_COUNTERFACTUAL", "new_model_calls": 0}
