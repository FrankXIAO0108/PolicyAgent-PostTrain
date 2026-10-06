"""Simulated durable merchant API. No tau2 tool is claimed to implement these writes."""
from copy import deepcopy
from typing import Protocol

from agent.cases.storage import Database, CaseError
from contracts.provenance import digest


class BusinessBackend(Protocol):
    def order(self, tenant, order_id): ...
    def execute(self, command_id, plan): ...
    def lookup(self, command_id): ...
    def event(self, command_id, event_id, kind, sequence, payload): ...


class SimulatedMerchant:
    def __init__(self, path):
        self.db = Database(path)
        self.next_fault = None  # Test-only; never exposed to customer/model tools.

    def seed(self, order):
        key = digest([order["tenant"], order["order_id"]])
        with self.db.tx() as db:
            if self.db.get(db, "order", key) is not None:
                raise CaseError("EXISTS", "Order already exists")
            self.db.put(db, "order", key, order | {"revision": order.get("revision", 1), "refunded_cents": order.get("refunded_cents", 0)})

    def order(self, tenant, order_id):
        with self.db.tx() as db:
            value = self.db.get(db, "order", digest([tenant, order_id]))
            if value is None:
                raise CaseError("NOT_FOUND", "Order not found")
            return value

    def lookup(self, command_id):
        with self.db.tx() as db:
            return self.db.get(db, "operation", command_id)

    def execute(self, command_id, plan):
        fault, self.next_fault = self.next_fault, None
        if fault == "timeout_before":
            raise TimeoutError("Simulated transport timeout before durable dispatch")
        with self.db.tx() as db:
            existing = self.db.get(db, "operation", command_id)
            if existing:
                if existing["request_hash"] != digest(plan):
                    raise CaseError("IDEMPOTENCY_CONFLICT", "Command key bound to other parameters")
                return existing
            key = digest([plan["tenant"], plan["order_id"]])
            order = self.db.get(db, "order", key)
            if not order or order["owner"] != plan["owner"] or order["revision"] != plan["order_revision"]:
                raise CaseError("STALE_ORDER", "Order changed; write was not performed")
            item = order["items"].get(plan["item_id"])
            if not item or plan["refund_method"] != order["payment_method"] or not plan.get("currency") or plan["currency"] != order.get("currency"):
                raise CaseError("INVALID_ACTION", "Unknown item or payment destination")
            if plan["action"] == "exchange":
                target = order["variants"].get(plan["target_item"])
                if not target or not target["available"] or target["product_id"] != item["product_id"]:
                    raise CaseError("STALE_ORDER", "Replacement is unavailable")
                if target["price_cents"] != item["price_cents"]:
                    raise CaseError("INVALID_ACTION", "Price-changing exchange requires human quotation")
            cap = order["shipping_cents"] if plan["action"] == "shipping_refund" else item["price_cents"]
            if type(plan["amount_cents"]) is not int or not 0 <= plan["amount_cents"] <= cap:
                raise CaseError("INVALID_ACTION", "Invalid refund amount")
            claim = digest([plan["tenant"], plan["order_id"], "SHIPPING" if plan["action"] == "shipping_refund" else plan["item_id"]])
            if self.db.get(db, "claim", claim):
                raise CaseError("ALREADY_CLAIMED", "This order entitlement already has an operation")
            state = {"exchange": "WAITING_RETURN", "return_refund": "WAITING_RETURN",
                     "refund_only": "REFUND_PROCESSING", "reship": "WAITING_REPLACEMENT",
                     "shipping_refund": "REFUND_PROCESSING"}[plan["action"]]
            op = {"command_id": command_id, "request_hash": digest(plan), "plan": deepcopy(plan),
                  "state": state, "sequence": 0, "events": [], "tracking": None,
                  "backend": "AUTHOR_DEFINED_SIMULATION", "refund_transaction": None}
            self.db.put(db, "operation", command_id, op)
            self.db.put(db, "claim", claim, {"command_id": command_id})
            order["revision"] += 1
            self.db.put(db, "order", key, order)
        if fault == "timeout_after":
            raise TimeoutError("Simulated response loss after commit")
        return op

    def event(self, command_id, event_id, kind, sequence, payload):
        from contracts.request_ledger import _safe
        if not isinstance(payload, dict) or set(payload) - {"tracking", "inspection_reference", "amount_cents", "transaction_id", "payment_method", "currency"}:
            raise CaseError("INVALID_EVENT", "Unknown event payload fields")
        try:
            _safe(payload)
        except ValueError as exc:
            raise CaseError("INVALID_EVENT", "Credential-like event data is forbidden") from exc
        event_key = digest([command_id, event_id])
        signature = digest([kind, sequence, payload])
        with self.db.tx() as db:
            op = self.db.get(db, "operation", command_id)
            if op is None:
                raise CaseError("NOT_FOUND", "Operation not found")
            duplicate = self.db.get(db, "event", event_key)
            if duplicate:
                if duplicate["signature"] != signature:
                    raise CaseError("IDEMPOTENCY_CONFLICT", "Event ID reused with different content")
                return op
            if type(sequence) is not int or sequence != op["sequence"] + 1:
                raise CaseError("EVENT_ORDER", "Out-of-order event; deliver predecessor first")
            state, action = op["state"], op["plan"]["action"]
            transitions = {
                ("WAITING_RETURN", "return_shipped"): "RETURN_IN_TRANSIT",
                ("WAITING_RETURN", "return_received"): "INSPECTION_PENDING",
                ("RETURN_IN_TRANSIT", "return_received"): "INSPECTION_PENDING",
                ("INSPECTION_PENDING", "inspection_accepted"): "WAITING_REPLACEMENT" if action == "exchange" else "REFUND_PROCESSING",
                ("INSPECTION_PENDING", "inspection_rejected"): "HUMAN_REVIEW",
                ("HUMAN_REVIEW", "manual_inspection_accepted"): "WAITING_REPLACEMENT" if action == "exchange" else "REFUND_PROCESSING",
                ("WAITING_REPLACEMENT", "replacement_shipped"): "REPLACEMENT_IN_TRANSIT",
                ("REPLACEMENT_IN_TRANSIT", "replacement_delivered"): "COMPLETED",
                ("REFUND_PROCESSING", "refund_settled"): "COMPLETED",
            }
            new = transitions.get((state, kind))
            if new is None:
                raise CaseError("INVALID_TRANSITION", "Event is invalid for current business state")
            if kind in {"return_shipped", "return_received", "replacement_shipped", "replacement_delivered"}:
                if not isinstance(payload.get("tracking"), str) or not payload["tracking"].strip():
                    raise CaseError("MISSING_INFORMATION", "Tracking evidence required")
                if kind == "replacement_delivered" and payload["tracking"] != op["tracking"]:
                    raise CaseError("INVALID_EVENT", "Shipment identity differs")
                op["tracking"] = payload["tracking"]
            if "inspection_" in kind and not payload.get("inspection_reference"):
                raise CaseError("MISSING_INFORMATION", "Merchant inspection reference required")
            if kind == "refund_settled":
                if (type(payload.get("amount_cents")) is not int
                        or payload["amount_cents"] != op["plan"]["amount_cents"] or not payload.get("transaction_id")
                        or payload.get("payment_method") != op["plan"]["refund_method"]
                        or payload.get("currency") != op["plan"].get("currency") or not payload.get("currency")):
                    raise CaseError("INVALID_EVENT", "Refund must match exact approved amount and transaction")
                tx_key = digest([op["plan"]["tenant"], payload["transaction_id"]])
                if self.db.get(db, "refund", tx_key):
                    raise CaseError("DUPLICATE_REFUND", "Transaction already consumed")
                op["refund_transaction"] = dict(payload)
                self.db.put(db, "refund", tx_key, {"command_id": command_id, **payload})
                key = digest([op["plan"]["tenant"], op["plan"]["order_id"]])
                order = self.db.get(db, "order", key)
                order["refunded_cents"] += payload["amount_cents"]
                order["revision"] += 1
                self.db.put(db, "order", key, order)
            op.update(state=new, sequence=sequence)
            op["events"].append({"event_id": event_id, "kind": kind, "sequence": sequence, "payload": payload})
            self.db.put(db, "operation", command_id, op)
            self.db.put(db, "event", event_key, {"signature": signature})
            return op
