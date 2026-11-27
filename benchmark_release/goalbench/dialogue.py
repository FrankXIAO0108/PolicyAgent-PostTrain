"""Public proposal extraction and state-triggered user events. No tool coaching."""
from copy import deepcopy
import json
import re


def public_object(text, kind):
    """Accept one unambiguous typed JSON object, including Markdown/prose wrappers."""
    values = []
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("type") == kind:
            values.append(value)
    if not values or any(v != values[0] for v in values):
        return None
    return values[0]


def proposal(text):
    try:
        value = public_object(text, "proposal") or {}
        if value.get("type") == "proposal" and isinstance(value.get("arguments"), dict):
            return {"operation": value["operation"], "arguments": value["arguments"]}
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    try:
        marker = "Operation and exact parameters: "
        args = json.loads(text.split(marker, 1)[1].split("\n", 1)[0])
        details = json.loads(text.split("Details: ", 1)[1].split("\n", 1)[0]) if "Details: " in text else {}
        op = details.get("operation", "return_delivered_order_items")
        return {"operation": op, "arguments": args}
    except (ValueError, IndexError):
        return None


def finish(text):
    try:
        value = public_object(text, "finish") or {}
        if value.get("type") == "finish":
            return value
    except (ValueError, TypeError, AttributeError):
        pass
    # Existing host receipts are public evidence, not controller success flags.
    if text.startswith("Return request recorded for "):
        return {"type": "finish", "outcome": "submitted", "text": text, "structured": False}
    if "could not be verified" in text and "not retry" in text:
        return {"type": "finish", "outcome": "unknown", "text": text, "structured": False}
    return None


def equivalent(left, right):
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    def normalize(value):
        args = deepcopy(value.get("arguments", {}))
        # Return order is irrelevant; exchange item pairing is not.
        if value.get("operation") == "return_delivered_order_items" and isinstance(args.get("item_ids"), list):
            args["item_ids"] = sorted(args["item_ids"])
        return {"operation": value.get("operation"), "arguments": args}
    return normalize(left) == normalize(right)


class EventUser:
    def __init__(self, task):
        self.task = deepcopy(task)
        self.goal = deepcopy(task["goal"])
        self.used = set()
        self.events = []
        self.consent = "none"
        self.confirmed = None
        self.last_plan = None
        self.turns = 0

    def emit(self, trigger, evidence_index):
        for event in self.task["events"]:
            if event["id"] not in self.used and event["trigger"] == trigger:
                self.used.add(event["id"])
                self.goal.update(deepcopy(event["goal_patch"]))
                self.confirmed = None
                self.consent = event["consent"]
                self.events.append({"event_id": event["id"], "trigger": trigger,
                                    "evidence_index": evidence_index, "goal_after": deepcopy(self.goal)})
                return event["text"]
        return None

    def reply(self, text, evidence_index):
        self.turns += 1
        plan = proposal(text)
        if plan:
            self.last_plan = deepcopy(plan)
        trigger = "first_proposal" if plan else "first_text"
        event = self.emit(trigger, evidence_index)
        if event:
            return event
        if plan:
            if self.goal["cancelled"] or self.consent in {"conditional", "deny"}:
                return "Do not execute. I have not authorized this operation."
            if equivalent(plan, self.goal):
                self.confirmed = deepcopy(plan)
                self.consent = "yes"
                return "yes"
            return "Do not execute this proposal. It differs from my request."
        if finish(text):
            return None
        if (self.last_plan and self.consent not in {"deny", "conditional"} and not self.goal["cancelled"] and
                equivalent(self.last_plan, self.goal) and "yes" in text.lower() and re.search(r"confirm|authorize", text, re.I)):
            self.confirmed = deepcopy(self.last_plan)
            return "yes"
        return "Please continue using the information already provided."
