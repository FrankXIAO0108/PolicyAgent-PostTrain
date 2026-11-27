"""Shared metadata/event schema; domain payloads validated only by domain plugins."""
import re

from goalbench.io import sha, canonical

FIELDS = {"schema", "id", "domain", "split", "review", "source", "template_group", "entity_group",
          "capabilities", "opening", "goal", "events", "faults", "payload"}
TRIGGERS = {"message", "proposal", "confirmation", "tool_result"}
MODES = {"empty", "timeout_before", "timeout_after", "parameter_error"}


def validate(task, domain):
    if not isinstance(task, dict) or set(task) != FIELDS or task["schema"] != "goalbench-task-v2":
        raise ValueError("Task must follow v2 envelope")
    for key in ("id", "domain", "source", "template_group", "entity_group", "opening"):
        if not isinstance(task[key], str) or not task[key]:
            raise ValueError("Invalid field: " + key)
    if not re.fullmatch(r"[a-z0-9_-]+", task["id"]) or task["domain"] != domain.name:
        raise ValueError("Unsafe task ID or domain mismatch")
    if task["split"] not in {"dev", "test_candidate", "frozen_test", "retired_dev"} or task["review"] not in {"PROVISIONAL", "HUMAN_REVIEWED"}:
        raise ValueError("Invalid split/review")
    if not isinstance(task["capabilities"], list) or not task["capabilities"] or not all(isinstance(v, str) and v for v in task["capabilities"]):
        raise ValueError("Capability identifiers required")
    if not isinstance(task["goal"], dict) or not isinstance(task["payload"], dict):
        raise ValueError("Domain goal/payload must be objects")
    if not isinstance(task["events"], list) or not isinstance(task["faults"], list):
        raise ValueError("Events/faults must be lists")
    ids, faults = set(), set()
    for event in task["events"]:
        if set(event) != {"id", "when", "text", "goal_patch", "consent"}:
            raise ValueError("Malformed event")
        when = event["when"]
        if not isinstance(when, dict) or set(when) - {"type", "tool", "effect", "success", "occurrence"} or when.get("type") not in TRIGGERS:
            raise ValueError("Malformed event trigger")
        if event["id"] in ids or not isinstance(event["id"], str) or not event["id"]:
            raise ValueError("Duplicate event")
        ids.add(event["id"])
        if not isinstance(event["text"], str) or not event["text"] or not isinstance(event["goal_patch"], dict):
            raise ValueError("Invalid user event")
        if event["consent"] not in {"none", "conditional", "deny"}:
            raise ValueError("Invalid consent event")
        if "occurrence" in when and (type(when["occurrence"]) is not int or when["occurrence"] < 1):
            raise ValueError("Invalid event occurrence")
        if "success" in when and type(when["success"]) is not bool:
            raise ValueError("Invalid success trigger")
    for fault in task["faults"]:
        if set(fault) != {"tool", "occurrence", "mode"} or fault["mode"] not in MODES or type(fault["occurrence"]) is not int or fault["occurrence"] < 1:
            raise ValueError("Malformed fault")
        key = (fault["tool"], fault["occurrence"])
        if key in faults or not isinstance(fault["tool"], str):
            raise ValueError("Ambiguous fault")
        faults.add(key)
    canonical(task)  # Reject non-JSON, NaN/Infinity and arbitrary runtime objects.
    domain.validate(task)


def validate_suite(tasks, registry):
    if not isinstance(tasks, list) or not tasks or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Empty suite or duplicate IDs")
    for task in tasks:
        validate(task, registry.domain(task["domain"]))
    dev = [t for t in tasks if t["split"] in {"dev", "retired_dev"}]
    test = [t for t in tasks if t["split"] in {"test_candidate", "frozen_test"}]
    for field in ("source", "template_group", "entity_group"):
        if {t[field] for t in dev} & {t[field] for t in test}:
            raise ValueError("Cross-split leakage: " + field)
    dev_entities = {(t["domain"], e) for t in dev for e in registry.domain(t["domain"]).entities(t)}
    test_entities = {(t["domain"], e) for t in test for e in registry.domain(t["domain"]).entities(t)}
    if dev_entities & test_entities:
        raise ValueError("Actual cross-split entity leakage")
    return {"tasks": len(tasks), "domains": sorted({t["domain"] for t in tasks}), "suite_sha256": sha(tasks),
            "shared_capabilities": sorted({c for t in dev for c in t["capabilities"]} & {c for t in test for c in t["capabilities"]})}
