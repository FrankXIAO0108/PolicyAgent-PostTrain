"""Versioned, source-bound simulation policy. Order facts remain backend-owned."""
from copy import deepcopy
import json
from pathlib import Path

from contracts.provenance import digest
from agent.cases.storage import CaseError


ISSUES = {"wrong_item", "damaged", "missing_item", "logistics", "shipping_dispute", "unwanted"}
ACTIONS = {"exchange", "return_refund", "refund_only", "reship", "shipping_refund"}


def validate_policy(policy):
    if not isinstance(policy, dict) or policy.get("scope") != "AUTHOR_DEFINED_SIMULATION_NOT_REAL_MERCHANT_POLICY":
        raise CaseError("INVALID_POLICY", "Only explicitly sourced simulation policy is supported")
    if (not isinstance(policy.get("version"), str) or not policy["version"].strip()
            or not isinstance(policy.get("source"), str) or not policy["source"].strip()
            or not isinstance(policy.get("platform"), dict) or set(policy["platform"]) != ISSUES
            or not isinstance(policy.get("shop", {}), dict)):
        raise CaseError("INVALID_POLICY", "Version, source and all scenario rules are required")
    for rules in [policy["platform"], policy.get("shop", {})]:
        if not set(rules) <= ISSUES:
            raise CaseError("INVALID_POLICY", "Unknown scenario")
        for rule in rules.values():
            if (not isinstance(rule, dict) or set(rule) != {"actions", "days", "evidence"}
                    or not isinstance(rule["actions"], list) or not all(isinstance(a, str) and a in ACTIONS for a in rule["actions"])
                    or not rule["actions"] or type(rule["days"]) is not int or rule["days"] < 0
                    or type(rule["evidence"]) is not bool):
                raise CaseError("INVALID_POLICY", "Malformed policy rule")
    return deepcopy(policy)


def load_policy(path):
    return validate_policy(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def eligibility(policy, case, order, today):
    from datetime import date
    issue = case["issue"]
    rule = policy["platform"][issue]
    binding = {"version": policy["version"], "source": policy["source"], "sha256": digest(policy),
               "platform_clause": issue, "shop_clause": policy.get("shop", {}).get(issue), "rule": rule}
    if issue in policy.get("shop", {}) and policy["shop"][issue] != rule:
        return "HUMAN_REVIEW", "POLICY_CONFLICT", binding
    if case["action"] not in rule["actions"]:
        return "HUMAN_REVIEW", "ACTION_NOT_ELIGIBLE", binding
    reference = order.get("ordered_on") if issue == "logistics" else order.get("delivered_on")
    try:
        age = (date.fromisoformat(today) - date.fromisoformat(reference)).days
    except (TypeError, ValueError):
        return "HUMAN_REVIEW", "AUTHORITATIVE_ORDER_DATE_MISSING", binding
    if age < 0 or age > rule["days"]:
        return "HUMAN_REVIEW", "OUTSIDE_POLICY_WINDOW", binding
    if issue == "logistics":
        if order["logistics"] != "lost":
            return "HUMAN_REVIEW", "LOGISTICS_INVESTIGATION_REQUIRED", binding
    elif order["status"] != "delivered":
        return "HUMAN_REVIEW", "ORDER_STATE_NOT_ELIGIBLE", binding
    if rule["evidence"] and not any(e["status"] == "VERIFIED" and e["issue"] == issue
                                    and e.get("item_id") == case["item_id"] and e.get("order_id") == order["order_id"]
                                    for e in case["evidence"]):
        return "NEEDS_EVIDENCE", "STAFF_VERIFIED_EVIDENCE_REQUIRED", binding
    return "ELIGIBLE", None, binding
