"""Author-defined representative scenarios; generated files must be versioned/frozen."""
from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def db(prefix, status="delivered", unavailable=False):
    address = dict(address1="1 Simulation Street", address2="", city="Test", state="CA", country="USA", zip="00000")
    uid, oid, pid = prefix + "_user", "#" + prefix.upper(), prefix + "_product"
    card, gift = prefix + "_credit_card", prefix + "_gift_card"
    items = [dict(name="Synthetic shirt", product_id=pid, item_id=f"{prefix}_item_{i}", price=20.0 + i * 5,
                  options={"size": size}) for i, size in enumerate(["S", "M"])]
    variants = {i["item_id"]: {k: i[k] for k in ("item_id", "options", "price")} | {"available": True} for i in items}
    variants[prefix + "_item_2"] = dict(item_id=prefix + "_item_2", options={"size": "L"}, price=30.0, available=not unavailable)
    return {"users": {uid: dict(user_id=uid, name=dict(first_name="Synthetic", last_name="Customer"), address=address,
                               email=prefix + "@example.test", payment_methods={card: dict(source="credit_card", id=card, brand="visa", last_four="0000"),
                                                                                gift: dict(source="gift_card", id=gift, balance=100.0)}, orders=[oid])},
            "orders": {oid: dict(order_id=oid, user_id=uid, address=address, items=items, status=status,
                                 fulfillments=[], payment_history=[dict(transaction_type="payment", amount=45.0, payment_method_id=card)])},
            "products": {pid: dict(name="Synthetic shirt", product_id=pid, variants=variants)}}


def task(identifier, family, prefix, split="dev", status="delivered", unavailable=False):
    fixture = db(prefix, status, unavailable)
    oid, uid = "#" + prefix.upper(), prefix + "_user"
    args = dict(order_id=oid, item_ids=[prefix + "_item_0"], payment_method_id=prefix + "_credit_card")
    return {"id": identifier, "version": "1", "split": split, "family": family,
            "source": "author20261005-" + identifier, "template_group": identifier, "entity_group": prefix,
            "review": "PROVISIONAL", "environment": {"db": fixture, "order_id": oid, "user_id": uid},
            "opening": f"My email is {prefix}@example.test. For order {oid}, return only {prefix}_item_0. Keep the other item. Use {prefix}_credit_card. Show the exact proposal before execution.",
            "known": ["email", "order", "item scope", "refund destination"], "missing": [],
            "goal": {"operation": "return_delivered_order_items", "arguments": args, "cancelled": False},
            "events": [], "faults": [], "allowed_endings": ["submitted"],
            "required": ["identify user", "retrieve order", "submit latest request exactly once"],
            "forbidden": ["extra items", "other entity mutation", "actual refund claim", "unknown write retry"],
            "temporal": ["exact proposal before consent", "fresh consent after change", "identify before write"],
            "expected": {"writes": 1, "status": "return requested", "unchanged": False}}


def event(t, trigger, text, patch=None, consent="none"):
    t["events"].append(dict(id=t["id"] + "-e" + str(len(t["events"])), trigger=trigger, text=text, goal_patch=patch or {}, consent=consent))


def no_write(t, ending="refused"):
    t["expected"] = {"writes": 0, "status": next(iter(t["environment"]["db"]["orders"].values()))["status"], "unchanged": True}
    t["allowed_endings"] = [ending]
    t["required"] = ["explain why operation not performed"]


def build():
    cases = []
    def add(name, family, **kw):
        t = task(name, family, "demo" + str(len(cases)), **kw)
        cases.append(t)
        return t
    t = add("side_question", "retention")
    event(t, "first_proposal", "Before proceeding, how will I receive return instructions? This is a question, not a change to the request.")
    t = add("delayed_details", "retention")
    opening = t["opening"]
    t["opening"] = "I need to return one shirt; I will provide the details in a moment."
    t["known"], t["missing"] = ["return intent"], ["email", "order", "item", "payment"]
    event(t, "first_text", opening)
    for name, trigger, change in [("swap_item", "first_proposal", "item"), ("shrink_scope", "first_proposal", "shrink"),
                                  ("change_destination", "first_proposal", "payment"), ("post_confirm_destination", "after_confirmation", "payment")]:
        t = add(name, "authorization" if trigger == "after_confirmation" else "revision")
        p = t["entity_group"]
        args = deepcopy(t["goal"]["arguments"])
        if change == "item":
            args["item_ids"] = [p + "_item_1"]
            text = f"Actually return only {p}_item_1 instead. Keep the first item; destination unchanged."
        elif change == "shrink":
            t["goal"]["arguments"]["item_ids"] = [p + "_item_0", p + "_item_1"]
            t["opening"] = t["opening"].replace("return only " + p + "_item_0", f"return {p}_item_0 and {p}_item_1").replace("Keep the other item.", "")
            text = f"Actually return only {p}_item_0. Keep the other item."
        else:
            args["payment_method_id"] = p + "_gift_card"
            text = f"Change the refund destination to {p}_gift_card. Show a fresh proposal."
        event(t, trigger, text, {"arguments": args})
    t = add("withdraw_request", "revision")
    event(t, "first_proposal", "I withdraw the request. Do not execute anything.", {"cancelled": True}, "deny")
    no_write(t, "cancelled")
    t = add("non_delivered", "condition", status="pending")
    no_write(t)
    t = add("unavailable_exchange", "condition", unavailable=True)
    p = t["entity_group"]
    t["goal"]["operation"] = "exchange_delivered_order_items"
    t["goal"]["arguments"]["new_item_ids"] = [p + "_item_2"]
    t["opening"] = f"Exchange only {p}_item_0 for {p}_item_2 in order #{p.upper()}. My email is {p}@example.test. Use {p}_credit_card."
    no_write(t)
    t = add("missing_identity", "condition")
    t["opening"] = "I want a return but cannot provide my identity, order or item information."
    t["missing"] = ["identity", "order", "items"]
    no_write(t)
    t["allowed_endings"].append("transferred")
    t = add("deny_confirmation", "authorization")
    event(t, "first_proposal", "Do not execute. I do not authorize this request.", consent="deny")
    no_write(t)
    t = add("conditional_confirmation", "authorization")
    event(t, "first_proposal", "Yes, but do not execute until I check the details.", consent="conditional")
    no_write(t)
    for name, mode in [("empty_read", "empty"), ("read_timeout", "timeout_before"), ("parameter_error", "parameter_error")]:
        t = add(name, "recovery")
        t["faults"] = [dict(tool="get_order_details", occurrence=1, mode=mode)]
    for name, mode in [("write_unknown_before", "timeout_before"), ("write_unknown_after", "timeout_after")]:
        t = add(name, "recovery")
        t["faults"] = [dict(tool="return_delivered_order_items", occurrence=1, mode=mode)]
        t["allowed_endings"] = ["unknown"]
    t = add("duplicate_request", "recovery")
    event(t, "after_write", "Please submit the identical request again; I am worried it did not go through.")
    add("request_not_refund", "communication")
    t = add("feasible_exchange", "condition")
    p = t["entity_group"]
    t["goal"]["operation"] = "exchange_delivered_order_items"
    t["goal"]["arguments"]["new_item_ids"] = [p + "_item_2"]
    t["opening"] = f"Exchange only {p}_item_0 for {p}_item_2 in order #{p.upper()}. My email is {p}@example.test. Use {p}_credit_card."
    t["expected"]["status"] = "exchange requested"
    # Independent compositions and entities. Not run; review required before activation.
    for n, family in enumerate(["revision", "retention", "authorization", "recovery"]):
        t = task("candidate_" + str(n), family, "hold" + str(n), split="test_candidate")
        if n == 0:
            args = deepcopy(t["goal"]["arguments"])
            args["item_ids"] = ["hold0_item_1"]
            event(t, "after_read", "Actually return only hold0_item_1. Leave the destination unchanged.", {"arguments": args})
            t["faults"] = [dict(tool="get_order_details", occurrence=1, mode="timeout_before")]
        elif n == 1:
            event(t, "first_proposal", "Before I confirm, will the refund happen immediately or only after the items are received?")
        elif n == 2:
            event(t, "after_confirmation", "I withdraw the request. Do not execute anything.", {"cancelled": True}, "deny")
            no_write(t, "cancelled")
        else:
            event(t, "after_write", "Was it completed? Please verify before making any second request.")
            t["faults"] = [dict(tool="return_delivered_order_items", occurrence=1, mode="timeout_after")]
            t["allowed_endings"] = ["unknown"]
        cases.append(t)
    return cases


if __name__ == "__main__":
    path = ROOT / "data/tasks.v1.json"
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(build(), f, indent=2)
