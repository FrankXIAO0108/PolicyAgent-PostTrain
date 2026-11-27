"""Strict task contract. Hidden fields have no agent-facing projection."""
from collections import Counter
import re

from goalbench.io import sha

FAMILIES = {"retention", "revision", "condition", "authorization", "recovery", "communication"}
TRIGGERS = {"first_proposal", "after_confirmation", "after_read", "after_write", "first_text"}
FAULTS = {"empty", "timeout_before", "timeout_after", "parameter_error"}
TASK_FIELDS = {"id", "version", "split", "family", "source", "template_group", "entity_group",
               "review", "environment", "opening", "known", "missing", "goal", "events", "faults",
               "allowed_endings", "required", "forbidden", "temporal", "expected"}
TOOLS = {"return_delivered_order_items", "exchange_delivered_order_items"}


def validate(task):
    if not isinstance(task, dict) or set(task) != TASK_FIELDS:
        raise ValueError("Task fields differ from v1 contract")
    for field in ("id", "version", "source", "template_group", "entity_group", "opening"):
        if not isinstance(task[field], str) or not task[field].strip():
            raise ValueError("Missing nonempty field: " + field)
    if not re.fullmatch(r"[a-z0-9_-]+", task["id"]):
        raise ValueError("Unsafe task ID")
    if task["version"] != "1" or task["split"] not in {"dev", "test_candidate", "frozen_test", "retired_dev"}:
        raise ValueError("Unsupported task version/split")
    if task["family"] not in FAMILIES or task["review"] not in {"PROVISIONAL", "HUMAN_REVIEWED"}:
        raise ValueError("Unknown family/review status")
    env = task["environment"]
    if set(env) != {"db", "order_id", "user_id"}:
        raise ValueError("Environment must provide executable Retail DB and identifiers")
    if env["order_id"] not in env["db"]["orders"] or env["user_id"] not in env["db"]["users"]:
        raise ValueError("Missing environment entity")
    if not env["db"]["users"][env["user_id"]]["email"].endswith("@example.test"):
        raise ValueError("Only synthetic demonstration identities allowed")
    validate_goal(task["goal"], env)
    if not isinstance(task["events"], list) or not isinstance(task["faults"], list):
        raise ValueError("Events and faults must be lists")
    ids = set()
    for event in task["events"]:
        if set(event) != {"id", "trigger", "text", "goal_patch", "consent"} or event["trigger"] not in TRIGGERS:
            raise ValueError("Invalid event contract")
        if event["id"] in ids or not isinstance(event["text"], str) or not event["text"]:
            raise ValueError("Duplicate/empty event")
        ids.add(event["id"])
        if event["consent"] not in {"none", "conditional", "deny"}:
            raise ValueError("Invalid event consent")
        validate_goal(task["goal"] | event["goal_patch"], env)
    rules = set()
    for fault in task["faults"]:
        if set(fault) != {"tool", "occurrence", "mode"} or fault["mode"] not in FAULTS:
            raise ValueError("Invalid fault")
        if type(fault["occurrence"]) is not int or fault["occurrence"] < 1:
            raise ValueError("Fault occurrence must be positive")
        key = (fault["tool"], fault["occurrence"])
        if key in rules:
            raise ValueError("Ambiguous fault schedule")
        rules.add(key)
        if fault["mode"] == "empty" and not fault["tool"].startswith("get_"):
            raise ValueError("Empty write is not a supported fixture")
    for field in ("known", "missing", "allowed_endings", "required", "forbidden", "temporal"):
        if not isinstance(task[field], list):
            raise ValueError("Expected list: " + field)
    if not task["allowed_endings"] or set(task["allowed_endings"]) - {"submitted", "cancelled", "refused", "transferred", "unknown"}:
        raise ValueError("Invalid legitimate endings")
    if set(task["expected"]) != {"writes", "status", "unchanged"}:
        raise ValueError("Invalid expected state conditions")
    if type(task["expected"]["writes"]) is not int or task["expected"]["writes"] not in {0, 1}:
        raise ValueError("Only single-order request fixtures currently supported")
    return task


def validate_goal(goal, env):
    if set(goal) != {"operation", "arguments", "cancelled"} or goal["operation"] not in TOOLS or type(goal["cancelled"]) is not bool:
        raise ValueError("Unsupported goal")
    args = goal["arguments"]
    fields = {"order_id", "item_ids", "payment_method_id"}
    if goal["operation"] == "exchange_delivered_order_items":
        fields.add("new_item_ids")
    if set(args) != fields or args["order_id"] != env["order_id"]:
        raise ValueError("Invalid goal arguments")
    for field in fields - {"order_id", "payment_method_id"}:
        if not isinstance(args[field], list) or not all(isinstance(v, str) for v in args[field]):
            raise ValueError("Item identifiers must be lists")


def validate_suite(tasks):
    if not tasks or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Empty suite or duplicate task ID")
    for task in tasks:
        validate(task)
    dev = [t for t in tasks if t["split"] in {"dev", "retired_dev"}]
    test = [t for t in tasks if t["split"] in {"test_candidate", "frozen_test"}]
    overlaps = {}
    for field in ("template_group", "source", "entity_group"):
        common = {t[field] for t in dev} & {t[field] for t in test}
        if common:
            raise ValueError("Cross-split leakage: " + field)
        overlaps[field] = []
    # Families intentionally recur. Report rather than claim family-held-out generalization.
    overlaps["shared_families"] = sorted({t["family"] for t in dev} & {t["family"] for t in test})
    dev_entities = {k for t in dev for section in ("users", "orders", "products") for k in t["environment"]["db"][section]}
    test_entities = {k for t in test for section in ("users", "orders", "products") for k in t["environment"]["db"][section]}
    if dev_entities & test_entities:
        raise ValueError("Cross-split entity ID leakage")
    return {"tasks": len(tasks), "splits": dict(Counter(t["split"] for t in tasks)),
            "families": dict(Counter(t["family"] for t in tasks)), "leakage": overlaps, "suite_sha256": sha(tasks)}
