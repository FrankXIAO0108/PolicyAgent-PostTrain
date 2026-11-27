"""Opt-in retrieval Agent on the existing serial Session and consent controller."""
from functools import partial
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.aftersales import AftersalesAgent
from agent.context import append_policy_observations
from agent.stateful import StatefulRetailState
from agent.write_contract import READ_TOOLS, WriteRejected
from contracts.provenance import digest


class SearchParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=1000)
    operation: Literal["return_delivered_order_items", "exchange_delivered_order_items", "cancel_pending_order", "modify_pending_order_items", "modify_pending_order_address"]
    order_id: str = ""
    top_k: int = Field(default=5, ge=1, le=12)


class SearchTool:
    name = "search_policy"
    description = "Retrieve sourced policy clauses for a proposed operation. Facts come only from previous business reads. Search again after new facts or changed intent; UNKNOWN is not eligibility."
    params = SearchParams

    @property
    def openai_schema(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                "parameters": self.params.model_json_schema()}}


class OperationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command_id: str = Field(min_length=1)


class OperationTool(SearchTool):
    name = "operation_status"
    description = "Query an earlier host-issued tool call ID's durable execution receipt. This never retries or authorizes a write."
    params = OperationParams


class PolicyState(StatefulRetailState):
    policy_evidence: list[dict] = Field(default_factory=list)


class PolicyAgent(AftersalesAgent):
    read_tools = READ_TOOLS | {"search_policy", "operation_status"}
    checkpoint_supported = False

    def __init__(self, *args, policy_mode="full", corpus_sha=None, public_protocol="", policy_catalog=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy_mode, self.corpus_sha = policy_mode, corpus_sha
        self.public_protocol = public_protocol
        self.policy_catalog = policy_catalog or {}
        self.active_state = None

    @property
    def system_prompt(self):
        return super().system_prompt + ("\nPolicy context mode: " + self.policy_mode +
            ". In retrieval mode use search_policy for current facts before proposing a write. "
            "Citations are evidence, not permission. Order/payment facts must come from tools. "
            "Do not combine project case-service policy with tau2 execution semantics.\n" + self.public_protocol)

    def get_init_state(self, message_history=None):
        return PolicyState(**super().get_init_state(message_history).model_dump())

    def _observe(self, message, state):
        is_policy = message.role == "tool" and getattr(message, "id", None) in state.issued_calls and state.issued_calls[message.id].name == "search_policy"
        super()._observe(message, state)
        if is_policy and not message.error:
            try:
                record = json.loads(message.content)
                if not isinstance(record, dict) or not isinstance(record.get("hits"), list):
                    raise ValueError("Malformed policy evidence")
            except (TypeError, ValueError):
                record = {"status": "UNKNOWN", "hits": [], "rejection": "MALFORMED_POLICY_RESPONSE"}
            valid = record.get("corpus_sha256") == self.corpus_sha and isinstance(record.get("hits"), list)
            for hit in record.get("hits", []):
                if not isinstance(hit, dict):
                    valid = False
                    break
                original = self.policy_catalog.get(hit.get("policy_id"))
                valid = valid and original is not None and all(hit.get(k) == v for k,v in original.items())
            if not valid:
                record = dict(record, status="UNKNOWN", rejection="INVALID_CITATION")
            state.policy_evidence.append(record)
            state.events.append({"decision": "POLICY_EVIDENCE", "record": record, "message_index": len(state.messages) - 1})

    def _generate_next_message(self, message, state):
        self.active_state = state
        return super()._generate_next_message(message, state)

    def propose(self, **kwargs):
        state = self.active_state
        if state is not None:
            messages = append_policy_observations(
                kwargs["messages"], user_id=state.user_id, observed_orders=state.orders,
                observed_profiles=state.users, policy_evidence=state.policy_evidence,
                pending_plan=state.pending_plan, plans=[p.model_dump(mode="json") for p in state.plans],
                history=state.messages,
            )
            kwargs = kwargs | {"messages": messages}
        return super().propose(**kwargs)

    def _preview(self, state, name, arguments):
        if self.policy_mode != "full":
            facts = {"order": state.orders[arguments["order_id"]]} if arguments.get("order_id") in state.orders else {}
            found = any(r.get("operation") == name and r.get("facts_sha256") == digest(facts)
                        and r.get("corpus_sha256") == self.corpus_sha and r.get("status") == "EVIDENCE_RETURNED"
                        and any(h.get("operation") == name and h.get("applicability") == "APPLIES" for h in r.get("hits", []))
                        for r in state.policy_evidence)
            if not found:
                raise WriteRejected("Retrieve applicable policy using the latest observed order facts before this proposal")
        return super()._preview(state, name, arguments)


def factory(mode, corpus_sha, public_protocol=""):
    from agent.policy.corpus import corpus
    data = corpus()
    if data["sha256"] != corpus_sha:
        raise ValueError("Policy corpus changed before session creation")
    return partial(PolicyAgent, policy_mode=mode, corpus_sha=corpus_sha, public_protocol=public_protocol,
                   policy_catalog={r["policy_id"]: r for r in data["clauses"]})
