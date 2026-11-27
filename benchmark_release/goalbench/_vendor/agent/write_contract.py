"""Deterministic previews for the opt-in pending-order agent, using observed data only."""
from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from typing import Any


SUPPORTED_WRITES = frozenset({
    "cancel_pending_order", "modify_pending_order_address", "modify_pending_order_items",
})
READ_TOOLS = frozenset({
    "calculate", "find_user_id_by_email", "find_user_id_by_name_zip",
    "get_user_details", "get_order_details", "get_product_details",
    "get_item_details", "list_all_product_types",
})
ADDRESS_FIELDS = frozenset({"address1", "address2", "city", "state", "country", "zip"})


class WriteRejected(ValueError):
    """No write was issued; the policy needs more evidence or a revised proposal."""


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def money(value: Any) -> Decimal:
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number < 0:
            raise WriteRejected("Invalid monetary evidence")
        return number.quantize(Decimal("0.01"))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise WriteRejected("Invalid monetary evidence") from exc


def preview_write(name, arguments, *, user_id, orders, users, products):
    """Return a user-visible quote plus expected order fields, never touch the DB."""
    if name not in SUPPORTED_WRITES:
        raise WriteRejected("Write tool is outside this variant's supported scope")
    if not user_id or user_id not in users:
        raise WriteRejected("Identify the user and fetch their profile first")
    order_id = arguments.get("order_id")
    order = orders.get(order_id)
    if not order or order.get("user_id") != user_id:
        raise WriteRejected("Fetch an order belonging to the identified user first")
    if order.get("status") != "pending":
        raise WriteRejected("Only a pending order is eligible for this write")
    expected = deepcopy(order)
    quote: dict[str, Any] = {"order_id": order_id, "operation": name}
    if name == "cancel_pending_order":
        if arguments.get("reason") not in {"ordered by mistake", "no longer needed"}:
            raise WriteRejected("Invalid cancellation reason")
        payments = order.get("payment_history")
        if not payments or any(p.get("transaction_type") != "payment" for p in payments):
            raise WriteRejected("Cancellation refund basis needs manual reconciliation")
        refunds = []
        for payment in payments:
            method = payment.get("payment_method_id")
            if method not in users[user_id].get("payment_methods", {}):
                raise WriteRejected("Refund destination is not in the identified user's profile")
            refunds.append({"transaction_type": "refund", "amount": float(money(payment["amount"])),
                            "payment_method_id": method})
        quote.update(scope="ENTIRE ORDER, not selected items", refunds=refunds,
                     timing="Gift card: immediate balance credit; other methods: 5-7 business days.")
        expected.update(status="cancelled", cancel_reason=arguments["reason"],
                        payment_history=deepcopy(payments) + refunds)
    elif name == "modify_pending_order_address":
        address = {k: arguments[k] for k in sorted(ADDRESS_FIELDS)}
        if any(not isinstance(v, str) or (not v.strip() and k != "address2")
               for k, v in address.items()):
            raise WriteRejected("A complete shipping address is required")
        expected["address"] = address
        quote.update(new_address=address, charge="No payment change by this operation")
    else:
        old_ids, new_ids = arguments.get("item_ids"), arguments.get("new_item_ids")
        if not old_ids or not isinstance(old_ids, list) or not isinstance(new_ids, list):
            raise WriteRejected("Nonempty old/new item lists are required")
        if len(old_ids) != len(new_ids) or not all(isinstance(i, str) for i in old_ids + new_ids):
            raise WriteRejected("Old/new item lists must have matching string entries")
        original = order.get("items", [])
        if Counter(old_ids) - Counter(i["item_id"] for i in original):
            raise WriteRejected("Requested item multiplicity exceeds the order")
        method_id = arguments.get("payment_method_id")
        method = users[user_id].get("payment_methods", {}).get(method_id)
        if not method:
            raise WriteRejected("Payment method does not belong to the identified user")
        remaining = list(enumerate(original))
        changes, difference = [], Decimal("0")
        for old, new in zip(old_ids, new_ids):
            if old == new:
                raise WriteRejected("New item must differ from the old one")
            index, item = next((i, item) for i, item in remaining if item["item_id"] == old)
            remaining = [(i, item) for i, item in remaining if i != index]
            variant = products.get(item["product_id"], {}).get("variants", {}).get(new)
            if not variant or variant.get("available") is not True:
                raise WriteRejected("Fetch an available variant of the same product first")
            old_price, new_price = money(item["price"]), money(variant["price"])
            difference += new_price - old_price
            expected["items"][index].update(item_id=new, price=float(new_price),
                                             options=deepcopy(variant.get("options", {})))
            changes.append({"old_item_id": old, "new_item_id": new,
                            "old_price": str(old_price), "new_price": str(new_price),
                            "new_options": variant.get("options", {})})
        if method.get("source") == "gift_card" and money(method.get("balance")) < difference:
            raise WriteRejected("Gift card balance is insufficient")
        quote.update(changes=changes, price_difference=str(difference),
                     payment_method_id=method_id,
                     payment_effect="charge" if difference > 0 else "refund" if difference < 0 else "no_change",
                     notice="This order's item modification can be submitted only once; include all changes.")
        expected["status"] = "pending (item modified)"
        expected["payment_history"] = deepcopy(order.get("payment_history", [])) + [{
            "transaction_type": "payment" if difference > 0 else "refund",
            "amount": float(abs(difference)), "payment_method_id": method_id,
        }]
    # Snapshot the exact observed facts used for the quote; extra reads cannot silently change it.
    return {"quote": quote, "expected_order": expected, "before_order": deepcopy(order),
            "user_id": user_id}


def order_matches(actual: Any, expected: dict[str, Any]) -> bool:
    """Compare exposed order fields, with cent-level normalization for money."""
    if not isinstance(actual, dict):
        return False

    def normalize(value, key=""):
        if key in {"price", "amount"} and value is not None:
            return str(money(value))
        if isinstance(value, dict):
            return {k: normalize(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        return value

    try:
        return normalize(actual) == normalize(expected)
    except WriteRejected:
        return False
