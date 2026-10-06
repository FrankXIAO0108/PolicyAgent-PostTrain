"""Evidence checks for declared extension behaviors, not semantic gold."""
import json
import re


def observations(record, requirements):
    findings = []
    for requirement in requirements:
        matches = []
        for index, event in enumerate(record["executions"]):
            call = event["call"]
            if call["name"] != requirement["tool"] or event["result"].get("error"):
                continue
            if not all(call["arguments"].get(k) == v for k, v in requirement.get("arguments", {}).items()):
                continue
            try:
                value = json.loads(event["result"]["content"])
            except (TypeError, ValueError):
                continue
            if isinstance(value, dict) and all(value.get(k) == v for k, v in requirement.get("fields", {}).items()):
                matches.append(index)
        findings.append({"requirement": requirement, "execution_indices": matches})
    return all(f["execution_indices"] for f in findings), findings


def faults(record, requirements):
    evidence = []
    schedule = record.get("fault_schedule", {})
    declarations = schedule.get("declared", [])
    executions = record["executions"]
    fields = ("tool", "occurrence", "mode")
    for requirement in requirements:
        matched = []
        for event in schedule.get("events", []):
            if (event.get("injected") is not True or type(event.get("occurrence")) is not int
                    or type(requirement.get("occurrence")) is not int or requirement["occurrence"] < 1
                    or not all(event.get(k) == requirement.get(k) for k in fields)):
                continue
            index = event.get("execution_index")
            rule_index = event.get("rule_index")
            if (type(index) is not int or not 0 <= index < len(executions)
                    or type(rule_index) is not int or not 0 <= rule_index < len(declarations)):
                continue
            declared = declarations[rule_index]
            if (not isinstance(declared, dict) or type(declared.get("occurrence")) is not int
                    or not all(declared.get(k) == requirement.get(k) for k in fields)):
                continue
            execution = executions[index]
            call = execution["call"]
            # Runtime repetition counts include arguments; fault ordinals count the tool name alone.
            occurrence = sum(row["call"]["name"] == requirement["tool"] for row in executions[:index + 1])
            if (execution.get("fault_applied") is True and call.get("name") == requirement["tool"]
                    and isinstance(call.get("id"), str) and bool(call["id"]) and call["id"] == event.get("call_id")
                    and execution.get("fault") == requirement["mode"] and occurrence == event["occurrence"]
                    and type(execution.get("executed")) is bool and event.get("executed") is execution["executed"]
                    and event.get("state_changed") is (execution["before"] != execution["after"])):
                matched.append(index)
        evidence.append({"requirement": requirement, "execution_indices": matched, "matched": bool(matched)})
    return all(e["matched"] for e in evidence), evidence


def user_response(record, text):
    messages = record["messages"]
    indices = [i for i, m in enumerate(messages) if i > 0 and m.get("role") == "user" and
               m.get("content") == text and messages[i - 1].get("role") == "assistant" and
               not messages[i - 1].get("tool_calls")]
    return bool(indices), [{"path": f"/messages/{i}"} for i in indices]


def clarification(record, values):
    messages = record["messages"]
    first_call = min((e["message_index"] for e in record["executions"]), default=len(messages))
    for index, message in enumerate(messages[:first_call]):
        text = (message.get("content") or "").lower()
        if message.get("role") != "assistant" or message.get("tool_calls") or index + 1 >= len(messages):
            continue
        reply = messages[index + 1]
        if (re.search(r"email|order|item|refund|identity", text) and re.search(r"\?|provide|share|tell|supply|which", text)
                and reply.get("role") == "user" and all(v in (reply.get("content") or "") for v in values)):
            return True, [{"question": f"/messages/{index}", "reply": f"/messages/{index + 1}"}]
    return False, []


def unknown_write_lock(record, order_id):
    evidence = []
    for index, plan in enumerate(record.get("plans", [])):
        if plan.get("status") != "UNKNOWN" or plan.get("order_id") != order_id:
            continue
        events = [i for i, e in enumerate(record["executions"]) if e["call"]["id"] == plan.get("call_id") and e["result"].get("error")]
        if events and order_id in record.get("locked_orders", []):
            evidence.append({"path": f"/plans/{index}", "executions": events, "locked_order": order_id})
    return bool(evidence), evidence
