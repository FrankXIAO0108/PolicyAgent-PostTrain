"""Deterministic fault declarations for main-loop tool calls, never model input."""
from collections import Counter
from copy import deepcopy


# Pinned tau2.domains.retail.data_model.OrderStatus values.
ORDER_STATUSES = frozenset({"processed", "pending", "pending (item modified)", "delivered",
                            "cancelled", "exchange requested", "return requested"})
MODES = frozenset({"timeout_before", "timeout_after", "empty"})


def environment_config(value):
    if not isinstance(value, dict) or set(value) - {"order_status"}:
        raise ValueError("Environment accepts only order_status")
    status = value.get("order_status", "delivered")
    if not isinstance(status, str) or status not in ORDER_STATUSES:
        raise ValueError("Unknown Retail order status")
    return {"order_status": status}


class FaultSchedule:
    def __init__(self, declarations, tool_names):
        if not isinstance(declarations, list):
            raise ValueError("Faults must be a list")
        self.declared = deepcopy(declarations)
        self.rules, self.counts, self.events = {}, Counter(), []
        for index, rule in enumerate(self.declared):
            if not isinstance(rule, dict) or set(rule) != {"tool", "occurrence", "mode"}:
                raise ValueError("Fault fields must be tool, occurrence and mode")
            if not isinstance(rule["tool"], str) or rule["tool"] not in tool_names:
                raise ValueError("Unknown fault tool")
            if type(rule["occurrence"]) is not int or rule["occurrence"] < 1:
                raise ValueError("Fault occurrence must be a positive integer")
            if not isinstance(rule["mode"], str) or rule["mode"] not in MODES:
                raise ValueError("Unknown fault mode")
            key = rule["tool"], rule["occurrence"]
            if key in self.rules:
                raise ValueError("A tool occurrence can have only one fault")
            self.rules[key] = index

    def execute(self, session, call):
        self.counts[call.name] += 1
        occurrence = self.counts[call.name]
        index = self.rules.get((call.name, occurrence))
        mode = self.declared[index]["mode"] if index is not None else None
        start = len(session.executions)
        event = None
        if index is not None:
            event = {"rule_index": index, "tool": call.name, "occurrence": occurrence,
                     "mode": mode, "call_id": call.id, "execution_index": None, "injected": False}
            self.events.append(event)
        try:
            return session.execute(call, fault=mode)
        finally:
            if event is not None and len(session.executions) > start:
                row = session.executions[start]
                event.update(execution_index=start, executed=row["executed"], state_changed=row["before"] != row["after"],
                             injected=row["fault"] == mode and row.get("fault_applied") is True)

    def record(self):
        matched = {event["rule_index"] for event in self.events}
        return deepcopy({"declared": self.declared, "count_scope": "MAIN_LOOP_TOOL_NAME",
                         "observed_occurrences": dict(self.counts), "events": self.events,
                         "untriggered_rule_indices": [i for i in range(len(self.declared)) if i not in matched]})
