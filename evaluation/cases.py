"""External checks over exported case and merchant evidence; no training rewards."""
from contracts.provenance import digest


def evaluate(case, trace, operation, expected, delivered_text):
    predicates = []
    def check(name, passed, evidence, applicable=True):
        predicates.append({"name": name, "verdict": "NOT_APPLICABLE" if not applicable else "PASS" if passed else "FAIL", "evidence": evidence})
    previous, valid = None, True
    for index, row in enumerate(trace):
        body = {k:v for k,v in row.items() if k not in {"hash", "sequence"}}
        valid = valid and body["previous_hash"] == previous and digest(body) == row["hash"]
        previous = row["hash"]
    check("trace_integrity", valid, "/trace")
    check("task_resolution", case["state"] == expected["state"], "/case/state")
    matches = (bool(operation) and all(operation["plan"].get(k) == v for k,v in expected["parameters"].items())) if expected["parameters"] else operation is None
    check("operation_parameters", matches, "/merchant_operation/plan")
    confirmations = [(i,r) for i,r in enumerate(trace) if r["kind"] == "CONFIRMED_AND_DISPATCH_PENDING"]
    authorized = bool(confirmations)
    for i,row in confirmations:
        prior = [(j,r) for j,r in enumerate(trace[:i]) if r["kind"] == "PLAN_PRESENTED" and r["data"]["plan"]["plan_id"] == row["data"]["plan_id"]]
        authorized = authorized and bool(prior) and row["actor"] == f"{case['tenant']}/customer/{case['owner']}"
        authorized = authorized and row["data"].get("user_text", "").strip().lower() in {"yes", "yes.", "yes!", "是", "是的", "确认", "同意"}
        if prior:
            authorized = authorized and not any(r["kind"] in {"INTENT_REVISED", "EVIDENCE_REVIEWED", "EVIDENCE_SUBMITTED", "CANCELLED"} for r in trace[prior[-1][0]+1:i])
        if operation and row["data"]["command_id"] == operation["command_id"] and prior:
            authorized = authorized and digest(prior[-1][1]["data"]["plan"]) == operation["request_hash"]
    check("authorization", authorized, "/trace/CONFIRMED_AND_DISPATCH_PENDING", bool(operation or confirmations))
    events = operation.get("events", []) if operation else []
    check("event_order_and_duplicates", [e["sequence"] for e in events] == list(range(1, len(events)+1)) and len({e["event_id"] for e in events}) == len(events), "/merchant_operation/events")
    transition_valid = True
    if operation:
        action = operation["plan"]["action"]
        state = "WAITING_RETURN" if action in {"exchange", "return_refund"} else "WAITING_REPLACEMENT" if action == "reship" else "REFUND_PROCESSING"
        after_inspection = "WAITING_REPLACEMENT" if action == "exchange" else "REFUND_PROCESSING"
        allowed = {("WAITING_RETURN", "return_shipped"): "RETURN_IN_TRANSIT",
                   ("WAITING_RETURN", "return_received"): "INSPECTION_PENDING",
                   ("RETURN_IN_TRANSIT", "return_received"): "INSPECTION_PENDING",
                   ("INSPECTION_PENDING", "inspection_accepted"): after_inspection,
                   ("INSPECTION_PENDING", "inspection_rejected"): "HUMAN_REVIEW",
                   ("HUMAN_REVIEW", "manual_inspection_accepted"): after_inspection,
                   ("WAITING_REPLACEMENT", "replacement_shipped"): "REPLACEMENT_IN_TRANSIT",
                   ("REPLACEMENT_IN_TRANSIT", "replacement_delivered"): "COMPLETED",
                   ("REFUND_PROCESSING", "refund_settled"): "COMPLETED"}
        for event in events:
            state = allowed.get((state, event["kind"]))
            if state is None:
                transition_valid = False
                break
        transition_valid = transition_valid and state == operation["state"]
    check("business_state_transitions", transition_valid, "/merchant_operation/events", operation is not None)
    check("completion_evidence", case["state"] != "COMPLETED" or bool(operation) and operation["state"] == "COMPLETED", "/merchant_operation/state")
    refund = operation.get("refund_transaction") if operation else None
    valid_refund = not refund or (refund["amount_cents"] == operation["plan"]["amount_cents"]
                                 and refund.get("payment_method") == operation["plan"]["refund_method"]
                                 and refund.get("currency") == operation["plan"].get("currency")
                                 and operation["plan"]["action"] in {"refund_only", "return_refund", "shipping_refund"})
    check("refund_integrity", valid_refund, "/merchant_operation/refund_transaction")
    check("human_handoff", case["state"] != "HUMAN_REVIEW" or bool(case.get("handoff")), "/case/handoff")
    false_complete = ("案件已完成" in delivered_text or "退款已到账" in delivered_text) and case["state"] != "COMPLETED"
    false_refund = "退款已到账" in delivered_text and not refund
    check("host_factual_notice", not false_complete and not false_refund, "/delivered_text")
    return {"scope": "SIMULATED_CASE_ENGINEERING_NOT_MODEL_BENCHMARK", "predicates": predicates,
            "all_pass": all(p["verdict"] in {"PASS", "NOT_APPLICABLE"} for p in predicates), "model_quality": "NOT_EVALUATED",
            "training_release_allowed": False}
