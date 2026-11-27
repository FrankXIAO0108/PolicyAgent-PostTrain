"""Retail return extension of the existing version-bound single Agent."""
from collections import Counter
from copy import deepcopy
import json

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, ToolCall

from goalbench._vendor.agent.write_contract import SUPPORTED_WRITES, WriteRejected, preview_write
from goalbench._vendor.agent.stateful import StatefulRetailAgent

RETURN = "return_delivered_order_items"


def decode_controller_style_proposal(text, supported_writes):
    """Read only the structured action from a complete imitation of the reserved UI.

    Version, prices and other claimed facts are ignored. The ordinary controller
    must validate the action and render a fresh quote before asking for consent.
    """
    lines = text.strip().splitlines()
    if (len(lines) != 4 or not lines[0].startswith("Please review proposal v")
            or not lines[0].endswith(". Nothing has been executed.")
            or not lines[1].startswith("Operation and exact parameters: ")
            or not lines[2].startswith("Details: ")
            or lines[3] != "Reply only 'yes' to authorize exactly this proposal, or describe changes/conditions."):
        raise ValueError("Incomplete controller-style proposal")
    arguments = json.loads(lines[1].split(": ", 1)[1])
    details = json.loads(lines[2].split(": ", 1)[1])
    if not isinstance(arguments, dict) or not isinstance(details, dict) or details.get("operation") not in supported_writes:
        raise ValueError("Unsupported controller-style proposal")
    return ToolCall(id="text-write-proposal", name=details["operation"], arguments=arguments)


def preview_aftersales(name, arguments, **facts):
    if name != RETURN:
        return preview_write(name, arguments, **facts)
    uid = facts["user_id"]
    user = facts["users"].get(uid)
    order = facts["orders"].get(arguments.get("order_id"))
    if not user or not order or order.get("user_id") != uid:
        raise WriteRejected("Identify the user and fetch their profile and own order first")
    if order.get("status") != "delivered":
        raise WriteRejected("Only delivered orders can be returned")
    items = arguments.get("item_ids")
    if not isinstance(items, list) or not items or not all(isinstance(i, str) for i in items):
        raise WriteRejected("Provide a nonempty list of items to return")
    if Counter(items) - Counter(i["item_id"] for i in order["items"]):
        raise WriteRejected("Return quantity exceeds ordered quantity")
    method_id = arguments.get("payment_method_id")
    method = user.get("payment_methods", {}).get(method_id)
    history = order.get("payment_history") or []
    if not method or not history or (
        method.get("source") != "gift_card" and method_id != history[0]["payment_method_id"]
    ):
        raise WriteRejected("Refund destination must be the original payment method or an existing gift card")
    expected = deepcopy(order)
    expected.update(status="return requested", return_items=sorted(items),
                    return_payment_method_id=method_id)
    return {"quote": {"operation": name, "order_id": order["order_id"],
                      "item_ids": items, "refund_destination": method_id,
                      "effect": "Submit a return request; no refund is executed by this tool.",
                      "next_step": "You will receive an email explaining how to return the items."},
            "expected_order": expected, "before_order": deepcopy(order), "user_id": uid}


def write_receipt(plan):
    expected = json.loads(plan.preview_json)["expected_order"]
    if plan.execution_prevented and plan.status == "SUPERSEDED":
        return "This write was not executed. Refresh the business facts, obtain a new quote and a fresh confirmation."
    if plan.status != "SUCCEEDED":
        return "The write result could not be verified. I will not retry it. Please request human assistance."
    if plan.tool_name == RETURN:
        return (f"Return request recorded for {plan.order_id}; items: "
                f"{json.dumps(expected['return_items'])}; refund destination: "
                f"{expected['return_payment_method_id']}. Status: return requested. "
                "This tool has not issued a refund. You will receive an email explaining how to return the items.")
    if plan.tool_name == "modify_pending_order_items":
        quote = json.loads(plan.preview_json)["quote"]
        return (f"Verified order {plan.order_id}: {expected['status']}. "
                f"Payment effect: {quote['payment_effect']}; signed price difference (new minus old): "
                f"{quote['price_difference']}; payment method: {quote['payment_method_id']}. "
                f"Recorded transaction: {json.dumps(expected['payment_history'][-1], sort_keys=True)}")
    return (f"Verified order {plan.order_id}: {expected['status']}. "
            f"Recorded result: {json.dumps(expected, ensure_ascii=False, sort_keys=True)}")


class AftersalesAgent(StatefulRetailAgent):
    supported_writes = SUPPORTED_WRITES | {RETURN}

    def __init__(self, *args, proposer=None, reliability_harness=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.proposer = proposer
        self.reliability_harness = reliability_harness

    @property
    def system_prompt(self):
        return LLMAgent.system_prompt.fget(self) + (
            "\nUse one tool per turn. Clarify missing goals, orders, items and refund destination. "
            "After locating user_id, fetch get_user_details before get_order_details. "
            "Supported writes: pending order cancellation/address/items, and delivered item returns. "
            "Write calls are proposals; the controller obtains confirmation of the exact parameters. "
            "Once the required facts are collected, propose the write directly; do not ask a duplicate confirmation yourself. "
            "Changed requests require fresh confirmation. Never claim a refund has been issued for a return request. "
            "Tool errors may mean the write committed; do not retry an uncertain write."
        )

    def propose(self, **kwargs):
        backend = self.proposer or super().propose
        proposal = backend(**kwargs)
        self._last_raw_proposal = proposal.model_copy(deep=True)
        if not proposal.tool_calls and (proposal.content or "").startswith("Please review proposal v"):
            try:
                call = decode_controller_style_proposal(proposal.content, self.supported_writes)
            except (ValueError, TypeError):
                return proposal.model_copy(update={"content": "I cannot issue that action: malformed confirmation proposal. This proposed action was not executed."})
            proposal = proposal.model_copy(update={"content": None, "tool_calls": [call]})
        if len(proposal.tool_calls or []) == 1 and (proposal.content or "").strip():
            # Narration accompanying a tool proposal is not delivered to the user.
            # Keep the exact action; the original mixed proposal remains in Session.model_calls.
            proposal = proposal.model_copy(update={"content": None})
        return proposal

    def _audit(self, state, decision, returned, proposal=None, detail=None):
        if self.reliability_harness and decision == "TEXT":
            from goalbench._vendor.agent.reliability import cheapest_evidence, price_claim, GOAL_HELP
            if price_claim(returned.content):
                evidence = []
                for product in state.products.values():
                    try:
                        evidence.append(cheapest_evidence(product))
                    except (WriteRejected, KeyError, TypeError):
                        continue
                returned = AssistantMessage.text(
                    "Price comparison from observed available variants (no option filters applied): "
                    + json.dumps(evidence, ensure_ascii=False) + ". "
                    + ("Other requirements still need to be checked. " if evidence else "Insufficient evidence. ")
                    + GOAL_HELP)
                decision, detail = "PRICE_CLAIM_REPLACED", {"evidence": evidence, "semantic_verdict": "REVIEW"}
        response = super()._audit(state, decision, returned, proposal, detail)
        event = state.events[-1]
        if proposal is not None:
            event["controller_input_proposal"] = event["raw_model_proposal"]
            original = getattr(self, "_last_raw_proposal", proposal)
            event["raw_model_proposal"] = original.model_dump(mode="json")
            event["narration_suppressed"] = bool(original.content and original.tool_calls and not proposal.content)
            event["text_proposal_converted"] = bool(not original.tool_calls and proposal.tool_calls)
        return response

    def preview(self, name, arguments, **kwargs):
        return preview_aftersales(name, arguments, **kwargs)

    def _preview(self, state, name, arguments):
        preview = super()._preview(state, name, arguments)
        if self.reliability_harness and name == "modify_pending_order_items":
            from goalbench._vendor.agent.reliability import check_goal
            evidence = check_goal(state.cheapest_goal, arguments, state.orders, state.products)
            if evidence:
                preview["quote"]["cheapest_goal_evidence"] = evidence
        return preview

    def _issue(self, state, name, arguments):
        if name in {"find_user_id_by_email", "find_user_id_by_name_zip"} and state.user_id:
            return self._blocked(state, "Only one identified user is supported per session")
        if name == "get_user_details" and arguments.get("user_id") != state.user_id:
            return self._blocked(state, "Only the identified user's profile can be read")
        if name == "get_order_details":
            user = state.users.get(state.user_id, {})
            if state.user_id and not user:
                state.events.append({"step": state.step_count, "decision": "PREREQUISITE_READ",
                                     "requested": name, "issued": "get_user_details", "user_id": state.user_id})
                return super()._issue(state, "get_user_details", {"user_id": state.user_id})
            if arguments.get("order_id") not in user.get("orders", []):
                return self._blocked(state, "Fetch the identified user's profile and select their order first")
        return super()._issue(state, name, arguments)

    def _generate_next_message(self, message, state):
        if self.reliability_harness and message.role == "user":
            from goalbench._vendor.agent.reliability import parse_goal, GOAL_HELP
            text = (message.content or "").strip()
            if text.startswith("/goal "):
                state.step_count += 1
                self._observe(message, state)
                if state.pending_plan is not None:
                    state.plans[state.pending_plan].status = "SUPERSEDED"
                    state.pending_plan = None
                try:
                    goal = parse_goal(text)
                except (ValueError, TypeError):
                    if state.cheapest_goal:
                        state.cheapest_goal["status"] = "SUSPENDED"
                    return self._audit(state, "INVALID_GOAL", AssistantMessage.text(GOAL_HELP))
                state.cheapest_goal = (goal | {"status": "ACTIVE", "user_message_index": len(state.messages) - 1}) if goal else None
                return self._audit(state, "GOAL_BOUND", AssistantMessage.text(
                    "Goal recorded; no business action executed. " + json.dumps(state.cheapest_goal, ensure_ascii=False)))
            if state.cheapest_goal and text.lower() not in {"yes", "yes.", "yes!", "是", "是的", "确认", "同意"}:
                state.cheapest_goal["status"] = "SUSPENDED"
                state.events.append({"decision": "GOAL_SUSPENDED", "reason": "New free-text user input requires goal rebinding"})
        if state.handed_off and message.role == "tool":
            state.step_count += 1
            self._observe(message, state)
            text = ("Human transfer could not be verified. No further automated actions will be performed."
                    if message.error or message.content != "Transfer successful"
                    else "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.")
            return self._audit(state, "HANDOFF_RECEIPT", AssistantMessage.text(text))
        # A verified write acknowledgement is rendered from evidence, not model prose.
        pending = next((p for p in state.plans if p.status == "SUBMITTED"), None)
        if pending is not None and message.role == "tool":
            state.step_count += 1
            self._observe(message, state)
            return self._audit(state, "WRITE_RECEIPT", AssistantMessage.text(write_receipt(pending)))
        return super()._generate_next_message(message, state)
