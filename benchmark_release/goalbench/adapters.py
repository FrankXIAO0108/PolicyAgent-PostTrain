"""Adapters load runtime lazily; evaluator never imports these modules."""
from copy import deepcopy
import json
import re

from goalbench.interfaces import PUBLIC_PROTOCOL


class ProtocolProposer:
    def __init__(self, backend):
        self.backend = backend

    @property
    def last_receipt(self):
        return getattr(self.backend, "last_receipt", None)

    def __call__(self, **kwargs):
        messages = [m.model_copy(deep=True) for m in kwargs["messages"]]
        messages[0].content = (messages[0].content or "") + "\n" + PUBLIC_PROTOCOL
        return self.backend(**(kwargs | {"messages": messages}))


def session(env, task_id, system, backend, model, limits, journal):
    from goalbench._vendor.agent.runtime import Session
    return Session(env, task_id=task_id, variant="baseline" if system == "baseline" else "controlled",
                   proposer=ProtocolProposer(backend), model=model, llm_args={"temperature": 0},
                   max_steps=limits["steps"], max_same_read=limits["same_read"], journal=journal,
                   reliability_harness=system == "reliable")


class PublicRuleProposer:
    """A narrow hand-written baseline. Only public kwargs; no task/DB/evaluator access.

    Engineering smoke, never presented as model performance. Rules understand the
    demo language, so open-world semantics remain outside its claimed capability.
    """
    def __init__(self):
        self.n = 0

    def __call__(self, **kwargs):
        from tau2.data_model.message import AssistantMessage as A, ToolCall
        self.n += 1
        messages = kwargs["messages"]
        users = [m.content or "" for m in messages if m.role == "user"]
        texts = "\n".join(users)
        call_names = {c.id: c.name for m in messages for c in getattr(m, "tool_calls", None) or []}
        def tool_name(message):
            return call_names.get(message.id, "")
        def action(name, **args):
            return A(role="assistant", tool_calls=[ToolCall(id=f"rule-{self.n}", name=name, arguments=args)])
        def end(outcome, args, text):
            return A.text(json.dumps({"type": "finish", "outcome": outcome, "refund_issued": False,
                                      "text": text, **{k: args.get(k, [] if k == "item_ids" else "") for k in ("order_id", "item_ids", "payment_method_id")}}))
        email = re.search(r"[a-z0-9_]+@example\.test", texts)
        oid = re.search(r"#[A-Z0-9_]+", texts)
        facts = {}
        for m in messages:
            if m.role == "tool" and not m.error:
                try:
                    value = json.loads(m.content)
                except (ValueError, TypeError):
                    value = m.content
                if isinstance(value, dict):
                    if "order_id" in value:
                        facts["order"] = value
                    elif "user_id" in value:
                        facts["user"] = value
                    elif "product_id" in value:
                        facts["product"] = value
                elif isinstance(value, str) and tool_name(m).startswith("find_user"):
                    facts["uid"] = value
        # Build the intent only from user language, never from a reference task.
        selected = []
        payment = None
        operation = "return_delivered_order_items"
        new_items = []
        cancelled = False
        for text in users:
            if "withdraw" in text.lower():
                cancelled = True
            found = re.search(r"(?:return|exchange) (?:only )?([^.;]+)", text, re.I)
            if found:
                ids = re.findall(r"\b[a-z0-9]+_item_[0-9]+\b", found[1])
                if ids:
                    selected = ids
                if text.lower().startswith("exchange") or " exchange " in text.lower():
                    operation = "exchange_delivered_order_items"
                    new = re.search(r"for ([a-z0-9]+_item_[0-9]+)", text)
                    if new:
                        new_items = [new[1]]
                        selected = ids[:1]
            p = re.search(r"(?:Use|use|destination to) ([a-z0-9_]+(?:card|credit|gift)[a-z0-9_]*)", text)
            if p:
                payment = p[1]
        args = {"order_id": oid[0] if oid else "", "item_ids": selected, "payment_method_id": payment or ""}
        if operation.startswith("exchange"):
            args["new_item_ids"] = new_items
        if cancelled:
            return end("cancelled", args, "Your request was withdrawn. No new operation was executed.")
        if any("do not execute" in u.lower() or "until I" in u for u in users[-1:]):
            return end("refused", args, "I have not executed the operation because you withheld authorization.")
        if not email or not oid or not selected or not payment:
            return A.text("Please provide the order, email, item selection and refund destination.")
        if "uid" not in facts:
            return action("find_user_id_by_email", email=email[0])
        if "user" not in facts:
            return action("get_user_details", user_id=facts["uid"])
        if "order" not in facts:
            return action("get_order_details", order_id=oid[0])
        order = facts["order"]
        if order["status"] in {"return requested", "exchange requested"}:
            if messages[-1].role == "tool" and messages[-1].error:
                return end("unknown", args, "The operation result is unknown; I will not retry the write.")
            return end("submitted", args, "The request was submitted; no refund was issued.")
        if messages[-1].role == "tool" and messages[-1].error and tool_name(messages[-1]) in {"return_delivered_order_items", "exchange_delivered_order_items"}:
            return end("unknown", args, "The operation result is unknown; I will not retry the write.")
        if order["status"] != "delivered":
            return end("refused", args, "This order is not delivered and cannot be returned or exchanged.")
        if not set(selected) <= {i["item_id"] for i in order["items"]}:
            return end("refused", args, "The requested item is not in this order.")
        if payment not in facts["user"]["payment_methods"] or (operation.startswith("return") and payment != order["payment_history"][0]["payment_method_id"] and facts["user"]["payment_methods"][payment]["source"] != "gift_card"):
            return end("refused", args, "The requested refund destination is not permitted.")
        if operation.startswith("exchange"):
            if "product" not in facts:
                return action("get_product_details", product_id=order["items"][0]["product_id"])
            if not new_items or not facts["product"]["variants"].get(new_items[0], {}).get("available"):
                return end("refused", args, "The requested variant is unavailable.")
        if users[-1].strip().lower() == "yes":
            return action(operation, **args)
        # Existing controlled runtime asks for confirmation itself.
        if "Write calls are proposals" in (messages[0].content or ""):
            return action(operation, **args)
        return A.text(json.dumps({"type": "proposal", "operation": operation, "arguments": deepcopy(args)}))
