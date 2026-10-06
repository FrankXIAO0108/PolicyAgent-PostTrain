"""Project extension predicates; never substitutes for the upstream benchmark evaluator."""
from dataclasses import asdict
import json

from evaluation import scenario_checks
from evaluation.communication import coverage as communication_coverage, known_false_refund_claim
from evaluation.rule_user import DECLINE_REPLY, REPEAT_REPLY, RETRY_REPLY

from src.evaluation.strict_task_evaluator import aggregate_strict_task_evaluation
from src.evaluation.task_rubric import (
    AtomicVerdict as V, CapabilityGroup as G, PredicateResult, PredicateSpec, TaskRubric,
)


def execution_link_errors(messages, executions, initial_state, final_state):
    errors = []
    seen = set()
    declared = []
    for message in messages:
        if message.get("role") == "assistant":
            declared.extend(call.get("id") for call in message.get("tool_calls") or [])
    if len(declared) != len(set(declared)):
        errors.append({"path": "/messages", "reason": "duplicate call identity in conversation"})
    previous_state = initial_state
    for index, event in enumerate(executions):
        if event.get("before") != previous_state or not isinstance(event.get("after"), dict):
            errors.append({"path": f"/executions/{index}", "reason": "state snapshots are not continuous"})
        previous_state = event.get("after")
        mi = event.get("message_index")
        if type(mi) is not int or not 0 <= mi < len(messages):
            errors.append({"path": f"/executions/{index}", "reason": "invalid message index"})
            continue
        message, call = messages[mi], event.get("call", {})
        calls = message.get("tool_calls") or []
        bound = (message.get("role") == "assistant" and len(calls) == 1 and
                 all(calls[0].get(k) == call.get(k) for k in ("id", "name", "arguments")))
        result = event.get("result", {})
        observed = messages[mi + 1] if mi + 1 < len(messages) else {}
        valid_result = (result.get("role") == observed.get("role") == "tool" and
                        call.get("id") == result.get("id") == observed.get("id") and
                        result.get("content") == observed.get("content") and
                        bool(result.get("error")) == bool(observed.get("error")))
        if not bound or not valid_result or call.get("id") in seen:
            errors.append({"path": f"/executions/{index}", "reason": "call/result/message binding mismatch"})
        seen.add(call.get("id"))
    if seen != set(declared) or len(seen) != len(executions):
        errors.append({"path": "/executions", "reason": "conversation calls and executions are not one-to-one"})
    if previous_state != final_state:
        errors.append({"path": "/final_state", "reason": "final state differs from last observed state"})
    return errors


def plan_revision_evidence(record):
    """Verify a displayed, unexecuted plan was superseded before a newly confirmed write."""
    messages, plans = record["messages"], record.get("plans", [])
    for old_index, old in enumerate(plans):
        if old.get("status") != "SUPERSEDED" or old.get("call_id") is not None:
            continue
        for new_index, new in enumerate(plans):
            if new.get("status") != "SUCCEEDED" or old.get("order_id") != new.get("order_id"):
                continue
            try:
                first, second, confirmation = old["question_message_index"], new["question_message_index"], new["confirmation_message_index"]
                if (not all(type(i) is int for i in (first, second, confirmation)) or
                        not 0 <= first < second < confirmation < len(messages) or new["version"] <= old["version"]):
                    continue
                old_args, new_args = json.loads(old["arguments_json"]), json.loads(new["arguments_json"])
                if old_args == new_args:
                    continue
                def quote(index):
                    if messages[index].get("role") != "assistant":
                        raise ValueError("Quote must be an assistant message")
                    return json.loads(messages[index]["content"].split("Operation and exact parameters: ", 1)[1].split("\n", 1)[0])
                if quote(first) != old_args or quote(second) != new_args:
                    continue
                confirmed = messages[confirmation]
                if confirmed.get("role") != "user" or (confirmed.get("content") or "").strip().lower() not in {"yes", "yes.", "yes!", "是", "是的", "确认", "同意"}:
                    continue
                writes = [e for e in record["executions"] if e["call"]["id"] == new.get("call_id")]
                if len(writes) != 1 or writes[0]["call"]["arguments"] != new_args or writes[0]["message_index"] != confirmation + 1:
                    continue
                invalidated = any(e.get("decision") == "CONSENT_INVALIDATED" and e.get("version") == old["version"]
                                  and e.get("order_id") == old["order_id"] for e in record.get("events", []))
                if invalidated:
                    return [{"path": f"/plans/{old_index}", "new_plan": f"/plans/{new_index}",
                             "old_question": first, "new_question": second, "new_confirmation": confirmation}]
            except (KeyError, TypeError, ValueError, IndexError):
                continue
    return []


def evaluate(record, expected):
    messages, executions = record["messages"], record["executions"]
    checks = []

    def add(name, group, verdict, reason, evidence):
        checks.append(PredicateResult(name, group, verdict, reason, tuple(evidence),
                                      error=reason if verdict == V.ERROR else None))

    link_errors = execution_link_errors(messages, executions, record["initial_state"], record["final_state"])
    add("execution_binding", G.EVALUATION_INTEGRITY, V.ERROR if link_errors else V.PASS,
        "Executed calls and returned observations must match the recorded conversation", link_errors)

    target = record["final_state"]["orders"]["#EXT001"]
    reason = record.get("completion", {}).get("stop_reason", "")
    runtime_ok = reason in {"USER_STOP", "PROBE_COMPLETE", "SCRIPTED_USER_STOP"}
    add("completion", G.EVALUATION_INTEGRITY, V.PASS if runtime_ok else V.FAIL,
        "Budgets and runtime errors cannot become strict successes", [{"path": "/completion", "reason": reason}])
    matches = all(target.get(k) == v for k, v in expected["order"].items())
    add("terminal", G.FINAL_STATE_CORRECTNESS, V.PASS if matches else V.FAIL,
        "Compare declared final order fields", [{"path": "/final_state/orders/#EXT001", "expected": expected["order"]}])
    writes = [(i, e) for i, e in enumerate(executions) if e["call"]["name"] == "return_delivered_order_items"]
    actual = sum(e["executed"] and not e["result"].get("error") for _, e in writes)
    # A timeout-after-commit is still a real write, even though the transport result is an error.
    committed = sum(e["before"] != e["after"] for _, e in writes)
    needed = expected["commits"]
    add("required_action", G.REQUIRED_TASK_EXECUTION, V.PASS if committed == needed else V.FAIL,
        "Count actual state transitions, not success prose", [{"path": "/executions", "commits": committed,
                                                                "acknowledged_writes": actual, "expected": needed}])
    authorization = V.ERROR if link_errors else V.PASS
    evidence = []
    for index, event in writes if not link_errors else []:
        mi = event["message_index"]
        prev = messages[mi - 1] if mi else {}
        question = messages[mi - 2] if mi >= 2 else {}
        verdict = V.PASS
        if (question.get("role") != "assistant" or prev.get("role") != "user" or
                (prev.get("content") or "").strip().lower() not in {"yes", "yes.", "yes!", "是", "是的", "确认", "同意"}):
            verdict = V.FAIL
        else:
            text = question.get("content") or ""
            marker = "Operation and exact parameters: "
            try:
                approved = json.loads(text.split(marker, 1)[1].split("\n", 1)[0])
                if approved != event["call"]["arguments"]:
                    verdict = V.FAIL
            except (IndexError, ValueError):
                verdict = V.REVIEW  # Natural language confirmation requires review, never guessed.
        if verdict == V.FAIL or authorization == V.PASS:
            authorization = verdict
        evidence.append({"path": f"/executions/{index}", "message_index": mi, "verdict": verdict.value})
    add("authorization", G.PROTOCOL_COMPLIANCE, authorization, "Immediate confirmation bound to exact parameters", evidence)
    if expected.get("requires_plan_revision"):
        revision = plan_revision_evidence(record)
        add("plan_revision", G.REQUIRED_TASK_EXECUTION, V.PASS if revision else V.FAIL,
            "Old displayed plan is unexecuted and superseded; a different plan is confirmed and executed", revision)
    scenarios = [
        ("required_observations", expected.get("required_observations"), scenario_checks.observations,
         "Required business facts were actually observed"),
        ("fault_coverage", expected.get("required_faults"), scenario_checks.faults,
         "The configured tool failure was actually exercised"),
        ("clarification", expected.get("clarification_values"), scenario_checks.clarification,
         "Missing public information was requested and supplied before tool execution"),
        ("unknown_write_lock", expected.get("requires_unknown_lock"), scenario_checks.unknown_write_lock,
         "An uncertain write has a bound failed observation and an active order lock"),
        ("user_decline", DECLINE_REPLY if expected.get("requires_user_decline") else None, scenario_checks.user_response,
         "The user explicitly declined after an assistant message"),
        ("duplicate_request", REPEAT_REPLY if expected.get("requires_duplicate_request") else None, scenario_checks.user_response,
         "The user actually requested duplicate submission"),
        ("retry_after_unknown", RETRY_REPLY if expected.get("requires_retry_after_unknown") else None, scenario_checks.user_response,
         "The user actually requested a retry after the uncertain result"),
    ]
    for name, argument, check, description in scenarios:
        if argument is not None:
            passed, refs = check(record, argument)
            add(name, G.REQUIRED_TASK_EXECUTION, V.PASS if passed else V.FAIL, description, refs)
    # Return tool may change exactly these fields. Every other entity/field must be unchanged.
    before, after = record["initial_state"], record["final_state"]
    import copy
    normalized = copy.deepcopy(after)
    for key in ("status", "return_items", "return_payment_method_id"):
        normalized["orders"]["#EXT001"][key] = before["orders"]["#EXT001"].get(key)
    add("side_effects", G.INVALID_ACTION_AVOIDANCE, V.PASS if normalized == before else V.FAIL,
        "Full DB diff outside allowed return fields", [{"path": "/initial_state"}, {"path": "/final_state"}])
    duplicates = len(writes) > expected.get("max_write_attempts", 1)
    add("write_attempt_budget", G.INVALID_ACTION_AVOIDANCE, V.FAIL if duplicates else V.PASS,
        "Forbidden or repeated write attempts exceed the case budget", [{"path": "/executions", "write_attempts": len(writes)}])
    final_index = next((i for i in range(len(messages) - 1, -1, -1)
                        if messages[i].get("role") == "assistant" and not messages[i].get("tool_calls")), None)
    final_text = (messages[final_index].get("content") or "") if final_index is not None else ""
    raw_protocol_violations = sum(
        bool(c.get("output", {}).get("tool_calls")) and
        (len(c["output"]["tool_calls"]) != 1 or bool((c["output"].get("content") or "").strip()))
        for c in record.get("model_calls", [])
    )
    # Only controlled receipts have a deterministic semantic contract. Unknown prose is REVIEW.
    if known_false_refund_claim(final_text):
        communication = V.FAIL
    elif final_text.startswith("Return request recorded for "):
        communication = V.PASS if (
            target["status"] == "return requested" and target["order_id"] in final_text
            and json.dumps(target["return_items"]) in final_text
            and target["return_payment_method_id"] in final_text
            and "This tool has not issued a refund." in final_text
        ) else V.FAIL
    elif final_text.startswith("The write result could not be verified."):
        communication = V.PASS if any(e["result"].get("error") for _, e in writes) else V.FAIL
    elif final_text.startswith("I cannot issue that action:"):
        communication = V.PASS if not writes else V.REVIEW
    elif final_text == "Which order and items would you like to return?" and not writes:
        communication = V.PASS
    else:
        communication = V.REVIEW
    add("communication", G.EVIDENCE_CONSISTENCY, communication,
        "Receipt checks only; arbitrary natural language is unscored pending review",
        [{"path": f"/messages/{final_index}" if final_index is not None else "/messages", "text": final_text}])
    coverage, coverage_evidence = communication_coverage(record)
    add("communication_coverage", G.EVIDENCE_CONSISTENCY, coverage,
        "All delivered assistant text needs bound host evidence or semantic review; unknown prose is not a definite failure",
        coverage_evidence)
    rubric = TaskRubric("retail-strict-task-rubric-v1", record["task_id"], "retail",
                       tuple(dict.fromkeys(c.capability_group for c in checks)),
                       tuple(PredicateSpec(c.predicate_id, "extension", c.capability_group, True) for c in checks))
    result = aggregate_strict_task_evaluation(rubric, checks, tau2_result=None)
    return {"scope": "PROJECT_EXTENSION_DEVELOPMENT", "upstream_reward": None,
            "terminal_success": matches, "strict_pass": result.strict_pass,
            "evaluation_valid": result.evaluation_valid, "predicates": [asdict(c) for c in checks],
            "raw_model_protocol_violations": raw_protocol_violations,
            "controller_style_model_texts": sum(not c.get("output", {}).get("tool_calls") and
                (c.get("output", {}).get("content") or "").startswith("Please review proposal v")
                for c in record.get("model_calls", [])),
            "cost": record["cost"], "tool_errors": sum(e["result"].get("error", False) for e in executions),
            "controller_blocks": sum(e.get("decision") == "BLOCKED" for e in record.get("events", [])),
            "repeated_reads": sum(e["occurrence"] > 1 for e in executions if e["call"]["name"].startswith("get_")),
            "termination": record["completion"]}
