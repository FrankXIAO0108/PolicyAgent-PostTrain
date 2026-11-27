"""Opt-in tau2 Agent with version-bound consent. Does not modify the legacy runtime."""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError
from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, UserMessage
from tau2.utils.llm_utils import generate

from goalbench._vendor.agent.write_contract import (
    READ_TOOLS, SUPPORTED_WRITES, WriteRejected, canonical, order_matches, preview_write,
)


class WritePlan(BaseModel):
    order_id: str
    version: int
    tool_name: str
    arguments_json: str
    preview_json: str
    status: Literal["WAITING_CONFIRMATION", "SUPERSEDED", "SUBMITTED", "SUCCEEDED", "UNKNOWN"]
    confirmation_message_index: int | None = None
    question_message_index: int
    call_id: str | None = None
    result_sha256: str | None = None
    execution_prevented: bool = False


class StatefulRetailState(LLMAgentState):
    """Host-owned, serializable session state; never accepted from model output."""
    session_id: str = Field(default_factory=lambda: uuid4().hex)
    user_id: str | None = None
    users: dict[str, dict[str, Any]] = Field(default_factory=dict)
    orders: dict[str, dict[str, Any]] = Field(default_factory=dict)
    products: dict[str, dict[str, Any]] = Field(default_factory=dict)
    plans: list[WritePlan] = Field(default_factory=list)
    pending_plan: int | None = None
    issued_calls: dict[str, ToolCall] = Field(default_factory=dict)
    locked_orders: set[str] = Field(default_factory=set)
    events: list[dict[str, Any]] = Field(default_factory=list)
    step_count: int = 0
    call_count: int = 0
    handed_off: bool = False
    cheapest_goal: dict[str, Any] | None = None


class StatefulRetailAgent(LLMAgent[StatefulRetailState]):
    """Single-session, single-thread controller; user confirmation is deliberately strict."""

    supported_writes = SUPPORTED_WRITES

    def propose(self, **kwargs):
        return generate(**kwargs)

    def preview(self, name, arguments, **kwargs):
        return preview_write(name, arguments, **kwargs)

    @property
    def system_prompt(self):
        return super().system_prompt + (
            "\nThis is the opt-in stateful pending-order variant. Identify the user, "
            "fetch their profile and order, and fetch product variants before proposing writes. "
            "Only cancellation, shipping-address and item changes on pending orders are supported. "
            "Your write call is a PROPOSAL: the controller displays exact parameters and a quote "
            "for confirmation before execution. Never claim it ran before its tool result. "
            "If a tool result is unknown, do not retry the write or claim success. "
            "Use one tool at a time, never mixed with user-facing text."
        )

    def get_init_state(self, message_history=None):
        if message_history:
            raise ValueError("Restore the full StatefulRetailState, not a message-only state")
        initial = super().get_init_state()
        return StatefulRetailState(**initial.model_dump())

    @staticmethod
    def _audit(state, decision, returned, proposal=None, detail=None):
        state.events.append({
            "step": state.step_count, "decision": decision,
            "raw_model_proposal": proposal.model_dump(mode="json") if proposal else None,
            "returned": returned.model_dump(mode="json"), "detail": detail,
        })
        return returned

    def _blocked(self, state, reason, proposal=None):
        return self._audit(state, "BLOCKED", AssistantMessage.text(
            f"I cannot issue that action: {reason}. This proposed action was not executed."
        ), proposal, reason)

    @staticmethod
    def _unknown(state, plan, reason):
        plan.status = "UNKNOWN"
        state.locked_orders.add(plan.order_id)
        state.events.append({"step": state.step_count, "decision": "RESULT_UNKNOWN",
                             "order_id": plan.order_id, "version": plan.version,
                             "detail": reason})

    def _observe(self, message, state):
        incoming = message.tool_messages if isinstance(message, MultiToolMessage) else [message]
        tool_messages = [m for m in incoming if m.role == "tool"]
        if len(tool_messages) > 1:
            for plan in state.plans:
                if plan.status == "SUBMITTED":
                    self._unknown(state, plan, "Multiple results violate the single-call protocol")
            raise ValueError("Only one tool result is allowed per step")
        expected_ids = set(state.issued_calls)
        for plan in state.plans:
            if plan.status == "SUBMITTED" and not any(m.id == plan.call_id for m in tool_messages):
                self._unknown(state, plan, "Expected write result is missing; no automatic retry")
        for msg in tool_messages:
            call = state.issued_calls.pop(msg.id, None)
            if call is None or msg.requestor != "assistant":
                raise ValueError("Unbound or replayed tool result; stop this session")
            try:
                payload = json.loads(msg.content or "")
            except (ValueError, TypeError):
                payload = None
            plan = next((p for p in state.plans if p.call_id == msg.id), None)
            if plan is not None:
                plan.result_sha256 = hashlib.sha256((msg.content or "").encode()).hexdigest()
                if plan.execution_prevented and plan.status == "SUBMITTED" and msg.error:
                    plan.status = "SUPERSEDED"
                    state.orders.pop(plan.order_id, None)
                    state.users.pop(state.user_id, None)
                    state.products.clear()
                    state.events.append({"step": state.step_count, "decision": "WRITE_PREVENTED",
                                         "order_id": plan.order_id, "version": plan.version})
                    continue
                expected = json.loads(plan.preview_json)["expected_order"]
                if plan.status == "SUBMITTED" and not msg.error and order_matches(payload, expected):
                    plan.status = "SUCCEEDED"
                    state.orders[plan.order_id] = deepcopy(payload)
                    # Payment balances may have changed; require a fresh profile before another write.
                    if plan.tool_name != "modify_pending_order_address":
                        state.users.pop(state.user_id, None)
                    state.events.append({"step": state.step_count, "decision": "RESULT_VERIFIED",
                                         "order_id": plan.order_id, "version": plan.version})
                else:
                    self._unknown(state, plan, "Tool error or returned order does not match the approved transition")
                continue
            if msg.error:
                # Never keep a stale observation after a failed refresh.
                if call.name == "get_order_details":
                    state.orders.pop(call.arguments.get("order_id"), None)
                elif call.name == "get_user_details":
                    state.users.pop(call.arguments.get("user_id"), None)
                elif call.name == "get_product_details":
                    state.products.pop(call.arguments.get("product_id"), None)
                elif call.name in {"find_user_id_by_email", "find_user_id_by_name_zip"}:
                    state.user_id = None
                continue
            if call.name in {"find_user_id_by_email", "find_user_id_by_name_zip"}:
                # Pinned tau2 returns plain strings verbatim, not JSON-quoted strings.
                identifier = payload if isinstance(payload, str) else (msg.content or "").strip()
                if not re.fullmatch(r"[a-zA-Z0-9_]+", identifier):
                    state.user_id = None
                else:
                    if state.user_id != identifier:
                        state.users.clear()
                        state.orders.clear()
                        state.products.clear()
                    state.user_id = identifier
            elif call.name in {"get_user_details", "get_order_details", "get_product_details"}:
                key, destination = {
                    "get_user_details": ("user_id", state.users),
                    "get_order_details": ("order_id", state.orders),
                    "get_product_details": ("product_id", state.products),
                }[call.name]
                identifier = call.arguments.get(key)
                destination.pop(identifier, None)
                if isinstance(payload, dict) and payload.get(key) == identifier:
                    destination[identifier] = deepcopy(payload)
        # Missing reads cannot authenticate or refresh anything later via an unsolicited result.
        for identifier in expected_ids - {m.id for m in tool_messages}:
            state.issued_calls.pop(identifier, None)
        state.messages.extend(incoming)

    def _preview(self, state, name, arguments):
        if arguments.get("order_id") in state.locked_orders:
            raise WriteRejected("This order has an unresolved write result and requires reconciliation")
        if any(p.status == "SUCCEEDED" and p.tool_name == name
               and p.arguments_json == canonical(arguments) for p in state.plans):
            raise WriteRejected("The identical operation already succeeded in this session")
        return self.preview(name, arguments, user_id=state.user_id, orders=state.orders,
                             users=state.users, products=state.products)

    @staticmethod
    def _issue(state, name, arguments):
        # A refresh that fails or never returns must not leave an old fact authoritative.
        if name in {"find_user_id_by_email", "find_user_id_by_name_zip"}:
            state.user_id = None
            state.users.clear()
            state.orders.clear()
            state.products.clear()
        elif name == "get_order_details":
            state.orders.pop(arguments.get("order_id"), None)
        elif name == "get_user_details":
            state.users.pop(arguments.get("user_id"), None)
        elif name == "get_product_details":
            state.products.pop(arguments.get("product_id"), None)
        elif name == "transfer_to_human_agents":
            state.handed_off = True
        state.call_count += 1
        call = ToolCall(id=f"stateful-{state.session_id}-{state.call_count}", name=name,
                        arguments=deepcopy(arguments), requestor="assistant")
        state.issued_calls[call.id] = call.model_copy(deep=True)
        return AssistantMessage(role="assistant", tool_calls=[call])

    def _generate_next_message(self, message, state):
        if not isinstance(state, StatefulRetailState):
            raise TypeError("StatefulRetailState required")
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("Only text interaction is supported")
        if state.step_count >= 200:
            raise RuntimeError("Stateful agent session step limit reached; preserve state")
        state.step_count += 1
        previous_index = len(state.messages) - 1
        self._observe(message, state)
        if state.handed_off:
            return self._audit(state, "HANDOFF_STOP", AssistantMessage.text(
                "A human handoff was requested. I will not perform further automated actions."
            ))
        pending = state.plans[state.pending_plan] if state.pending_plan is not None else None
        state.pending_plan = None
        if pending is not None:
            exact_yes = isinstance(message, UserMessage) and (message.content or "").strip().lower() in {
                "yes", "yes.", "yes!", "是", "是的", "确认", "同意",
            }
            if exact_yes and previous_index == pending.question_message_index:
                arguments = json.loads(pending.arguments_json)
                try:
                    current = self._preview(state, pending.tool_name, arguments)
                    if canonical(current) != pending.preview_json:
                        raise WriteRejected("Observed business facts changed; a new quote is required")
                except (WriteRejected, KeyError, TypeError) as exc:
                    pending.status = "SUPERSEDED"
                    return self._blocked(state, str(exc))
                pending.confirmation_message_index = len(state.messages) - 1
                response = self._issue(state, pending.tool_name, arguments)
                pending.status = "SUBMITTED"
                pending.call_id = response.tool_calls[0].id
                return self._audit(state, "APPROVED_EXACT_PLAN", response,
                                   detail={"version": pending.version, "order_id": pending.order_id})
            pending.status = "SUPERSEDED"
            state.events.append({"step": state.step_count, "decision": "CONSENT_INVALIDATED",
                                 "order_id": pending.order_id, "version": pending.version})

        proposal = self.propose(model=self.llm, tools=self.tools,
                            messages=state.system_messages + state.messages,
                            call_name="stateful_agent_response", **self.llm_args)
        calls = proposal.tool_calls or []
        if not calls:
            return self._audit(state, "TEXT", proposal, proposal)
        if len(calls) != 1 or (proposal.content or "").strip():
            return self._blocked(state, "Use exactly one tool and no accompanying text", proposal)
        call = calls[0]
        available = {tool.name: tool for tool in self.tools}
        if call.name not in available or call.name not in READ_TOOLS | self.supported_writes | {"transfer_to_human_agents"}:
            return self._blocked(state, "Tool is not supported by this variant", proposal)
        tool = available[call.name]
        try:
            if set(call.arguments) - set(tool.params.model_fields):
                raise WriteRejected("Unexpected tool parameter")
            tool.params.model_validate(call.arguments, strict=True)
            canonical(call.arguments)
        except (ValidationError, WriteRejected, TypeError, ValueError) as exc:
            return self._blocked(state, f"Invalid tool parameters ({type(exc).__name__})", proposal)
        identity_fields = {
            "find_user_id_by_email": ("email",),
            "find_user_id_by_name_zip": ("first_name", "last_name", "zip"),
        }.get(call.name)
        if identity_fields:
            # Lookup success alone must not let the model invent the user's credentials.
            supplied = any(
                all(re.search(r"(?<![\w@.])" + re.escape(str(call.arguments[k]).lower())
                              + r"(?![\w@]|\.[\w])", (m.content or "").lower())
                    for k in identity_fields)
                for m in state.messages if m.role == "user"
            )
            if not supplied:
                return self._blocked(state, "Ask the user to supply identity lookup fields", proposal)
        if call.name not in self.supported_writes:
            response = self._issue(state, call.name, call.arguments)
            if not response.tool_calls:
                return response
            return self._audit(state, "READ_OR_TRANSFER", response, proposal)
        try:
            preview = self._preview(state, call.name, call.arguments)
        except (WriteRejected, KeyError, TypeError, StopIteration) as exc:
            return self._blocked(state, str(exc) or "Incomplete business evidence", proposal)
        order_id = call.arguments["order_id"]
        version = 1 + max((p.version for p in state.plans if p.order_id == order_id), default=0)
        plan = WritePlan(order_id=order_id, version=version, tool_name=call.name,
                         arguments_json=canonical(call.arguments), preview_json=canonical(preview),
                         status="WAITING_CONFIRMATION", question_message_index=len(state.messages))
        state.plans.append(plan)
        state.pending_plan = len(state.plans) - 1
        response = AssistantMessage.text(
            f"Please review proposal v{version}. Nothing has been executed.\n"
            f"Operation and exact parameters: {plan.arguments_json}\n"
            f"Details: {canonical(preview['quote'])}\n"
            "Reply only 'yes' to authorize exactly this proposal, or describe changes/conditions."
        )
        return self._audit(state, "AWAITING_CONFIRMATION", response, proposal,
                           {"order_id": order_id, "version": version})


def create_stateful_retail_agent(tools, domain_policy, **kwargs):
    return StatefulRetailAgent(tools=tools, domain_policy=domain_policy,
                               llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"))


def register_stateful_retail_agent():
    """Explicit opt-in only; importing this module does not touch the registry."""
    from tau2.registry import registry

    if registry.get_agent_factory("stateful_retail_agent") is None:
        registry.register_agent_factory(create_stateful_retail_agent, "stateful_retail_agent")
