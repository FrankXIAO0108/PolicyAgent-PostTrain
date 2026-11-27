"""Opt-in controls derived from public observations, never task evaluation answers."""
import json
import re

from goalbench._vendor.agent.write_contract import WriteRejected, money


VERSION = "retail-reliability-v1"
GOAL_HELP = ('Use /goal {"product_id":"...","options":{}} to require the cheapest '
             'available variant of that product, with exact option filters; /goal clear removes it.')


def cheapest_evidence(product, options=None):
    """Return every tied minimum within the explicit option scope; no recommendation."""
    options = options or {}
    variants = product.get("variants")
    if not isinstance(variants, dict) or not variants:
        raise WriteRejected("Product variant evidence is missing")
    eligible = []
    for identifier, variant in variants.items():
        if variant.get("available") is True and all(variant.get("options", {}).get(k) == v for k, v in options.items()):
            eligible.append((identifier, money(variant.get("price"))))
    if not eligible:
        raise WriteRejected("No available variants match the explicit option scope")
    minimum = min(price for _, price in eligible)
    return {"product_id": product["product_id"], "options": options,
            "minimum_price": str(minimum), "item_ids": sorted(i for i, p in eligible if p == minimum),
            "scope": "Observed available variants only; other user preferences are not inferred"}


def parse_goal(text):
    if text.strip() == "/goal clear":
        return None
    value = json.loads(text.strip()[6:])
    if (not isinstance(value, dict) or set(value) != {"product_id", "options"}
            or not isinstance(value["product_id"], str) or not value["product_id"]
            or not isinstance(value["options"], dict)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in value["options"].items())):
        raise ValueError("Invalid goal schema")
    return value


def check_goal(goal, arguments, orders, products):
    if not goal:
        return None
    if goal["status"] != "ACTIVE":
        raise WriteRejected("User message changed after goal binding; rebind or clear the goal")
    product_id = goal["product_id"]
    product = products.get(product_id)
    if not product:
        raise WriteRejected("Fetch the goal product before proposing a modification")
    evidence = cheapest_evidence(product, goal["options"])
    order = orders.get(arguments.get("order_id"), {})
    items = {i["item_id"]: i for i in order.get("items", [])}
    covered = False
    for old, new in zip(arguments.get("item_ids", []), arguments.get("new_item_ids", [])):
        if items.get(old, {}).get("product_id") == product_id:
            covered = True
            if new not in evidence["item_ids"]:
                raise WriteRejected("Selected item violates the bound cheapest goal: " + json.dumps(evidence))
    if not covered:
        raise WriteRejected("Modification does not address the bound product goal")
    return evidence


def price_claim(text):
    # Narrow diagnostic scope, not a general natural-language entailment verifier.
    if re.fullmatch(r"\s*(?:Do you want|Would you like|Are you asking for)[^.!?]*\?\s*", text or "", re.I):
        return False
    return bool(re.search(r"\bcheapest\b|\blowest.price\b|\bno cheaper\b|最便宜|最低价", text or "", re.I))


def error_recovery(call, result):
    if not result.error:
        return None
    if call.name == "calculate" and "Invalid characters in expression" in (result.content or ""):
        return {"category": "INVALID_CALCULATOR_EXPRESSION", "retry": "CHANGED_PROPOSAL_ONLY",
                "feedback": "calculate accepts only digits, + - * / ( ) . and spaces. min/max and identifiers are unsupported. Use observed variant prices to compare, then submit arithmetic with numeric operands."}
    if call.name not in {"calculate", "get_user_details", "get_order_details", "get_product_details",
                         "get_item_details", "find_user_id_by_email", "find_user_id_by_name_zip", "list_all_product_types"}:
        return {"category": "WRITE_OR_HANDOFF_UNCERTAIN", "retry": "NEVER_AUTOMATIC",
                "feedback": "Reconcile the actual state; do not repeat an uncertain write."}
    return {"category": "READ_ERROR", "retry": "FRESH_MODEL_DECISION_WITHIN_BUDGET",
            "feedback": "A failed read is not evidence that an entity is absent. Correct parameters or clarify the request."}
