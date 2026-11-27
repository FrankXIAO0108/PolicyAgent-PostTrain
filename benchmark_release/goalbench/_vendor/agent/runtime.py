"""Serial Retail runtime. Evaluator state never enters the model context."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time
from uuid import uuid4

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage
from tau2.domains.retail.environment import get_environment

from goalbench._vendor.agent.aftersales import AftersalesAgent
from goalbench._vendor.agent.tool_response import validate_read_response
from goalbench._vendor.agent.write_contract import READ_TOOLS, canonical, order_matches

from goalbench._vendor.contracts.provenance import ROOT as ROOT, PIN as PIN, git as git
from goalbench._vendor.contracts.provenance import digest, save, provenance


def extension_environment(status="delivered"):
    """Author-defined synthetic entities, real pinned Retail tools. No official tasks read."""
    from tau2.domains.retail.data_model import RetailDB
    env = get_environment()
    address = dict(address1="1 Test Street", address2="", city="Test", state="CA", country="USA", zip="00000")
    items = [dict(name="Test shirt", product_id="ext_product", item_id=f"ext_item_{i}",
                  price=25.0, options={"size": size}) for i, size in enumerate(["S", "M"])]
    methods = {"credit_card_ext": dict(source="credit_card", id="credit_card_ext", brand="visa", last_four="0000"),
               "gift_card_ext": dict(source="gift_card", id="gift_card_ext", balance=0.0),
               "paypal_ext": dict(source="paypal", id="paypal_ext")}
    db = RetailDB.model_validate({
        "users": {"ext_user": dict(user_id="ext_user", name=dict(first_name="Test", last_name="User"),
                                   address=address, email="aftersales@example.test", payment_methods=methods,
                                   orders=["#EXT001"])},
        "orders": {"#EXT001": dict(order_id="#EXT001", user_id="ext_user", address=address, items=items,
                                   status=status, fulfillments=[], payment_history=[dict(
                                       transaction_type="payment", amount=50.0, payment_method_id="credit_card_ext")])},
        "products": {"ext_product": dict(name="Test shirt", product_id="ext_product", variants={
            i["item_id"]: {k: i[k] for k in ("item_id", "options", "price")} | {"available": True} for i in items})},
    })
    env.tools.db = db
    return env


class ProposalBaseline(LLMAgent):
    """Upstream LLMAgent semantics with dependency injection, for the same probe source."""
    def __init__(self, *args, proposer, **kwargs):
        super().__init__(*args, **kwargs)
        self.proposer = proposer

    def _generate_next_message(self, message, state):
        state.messages.append(message)
        return self.proposer(model=self.llm, tools=self.tools,
                             messages=state.system_messages + state.messages, **self.llm_args)


class Session:
    def __init__(self, env, *, task_id, variant="controlled", proposer=None, model="offline-probe",
                 llm_args=None, max_steps=60, max_same_read=3, journal=None, reliability_harness=False):
        if variant not in {"baseline", "controlled"} or not 1 <= max_steps <= 200 or max_same_read < 1:
            raise ValueError("Invalid variant or execution budget")
        self.env, self.task_id, self.variant = env, task_id, variant
        self.model, self.llm_args = model, llm_args or {"temperature": 0.0, "seed": 300}
        self.max_steps, self.max_same_read = max_steps, max_same_read
        self.run_id = uuid4().hex
        self.executions, self.model_calls = [], []
        self.counts = Counter()
        self.stop_reason = None
        if not isinstance(reliability_harness, bool):
            raise ValueError("reliability_harness must be boolean")
        if reliability_harness and variant != "controlled":
            raise ValueError("Reliability controls require the controlled variant")
        self.reliability_harness = reliability_harness
        self.harness_events, self.failed_calls = [], {}
        self.empty_repairs = 0
        self.journal = Path(journal) if journal else None
        self.before = env.tools.db.model_dump(mode="json")
        self.started = time.perf_counter()
        self.steps = 0
        if proposer is None:
            from tau2.utils.llm_utils import generate
            proposer = generate
        self.backend = proposer
        factory = AftersalesAgent if variant == "controlled" else ProposalBaseline
        self.agent = factory(tools=env.get_tools(), domain_policy=env.get_policy(),
                             llm=model, llm_args=self.llm_args, proposer=self._propose,
                             **({"reliability_harness": reliability_harness} if variant == "controlled" else {}))
        self.state = self.agent.get_init_state()

    def _event(self, row):
        if self.journal:
            with self.journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _propose(self, **kwargs):
        from goalbench._vendor.agent.local_backend import EmptyModelResponse
        from goalbench._vendor.agent.reliability import cheapest_evidence
        if self.reliability_harness:
            evidence = []
            for product in self.state.products.values():
                try:
                    evidence.append(cheapest_evidence(product))
                except (ValueError, KeyError, TypeError):
                    continue
            if evidence:
                kwargs = self._with_feedback(kwargs, "Host price facts from public reads; no preference inferred: " + json.dumps(evidence))
        while True:
            try:
                reply = self._single_propose(**kwargs)
                if self.reliability_harness and not reply.tool_calls and not (reply.content or "").strip():
                    raise EmptyModelResponse("Empty public model turn")
                return reply
            except EmptyModelResponse:
                if not self.reliability_harness or self.empty_repairs >= 1:
                    self.stop_reason = "EMPTY_MODEL_TURN_LIMIT"
                    raise
                self.empty_repairs += 1
                event = {"decision": "EMPTY_TURN_CONTINUATION", "model_call_index": len(self.model_calls) - 1,
                         "reason": "Empty turn is not evidence of task completion; one new decision allowed"}
                self.harness_events.append(event)
                self._event({"kind": "harness", "data": event})
                kwargs = self._with_feedback(kwargs, "Your last completed generation had no public action. The customer has not stopped. Continue from the actual history: choose a tool, ask a necessary question, or explain the verified result. Do not invent user confirmation or tool results.")

    @staticmethod
    def _with_feedback(kwargs, text):
        messages = [m.model_copy(deep=True) for m in kwargs["messages"]]
        if not messages or messages[0].role != "system":
            raise ValueError("Host feedback requires the runtime system prompt")
        messages[0].content = (messages[0].content or "") + "\n[Host execution feedback]\n" + text
        return kwargs | {"messages": messages}

    def _single_propose(self, **kwargs):
        started = time.perf_counter()
        view = [m.model_dump(mode="json", exclude={"raw_data"}) for m in kwargs["messages"]]
        row = {"messages": view, "tools": [t.openai_schema for t in kwargs["tools"]],
               "model": self.model, "sampling": self.llm_args}
        try:
            reply = self.backend(**kwargs)
            row.update(output=reply.model_dump(mode="json", exclude={"raw_data"}),
                       usage=reply.usage, cost=reply.cost,
                       parsed_action="TOOL_PROPOSAL" if reply.tool_calls else "TEXT" if (reply.content or "").strip() else "EMPTY")
            return reply
        except Exception as exc:
            row["error_type"] = type(exc).__name__  # Never serialize provider exception strings / credentials.
            raise
        finally:
            receipt = getattr(self.backend, "last_receipt", None)
            row.setdefault("parsed_action", "UNPARSED")
            row["generation_finish_reason"] = None
            if receipt is not None:
                row["backend_receipt"] = deepcopy(receipt)
                response = receipt.get("response") or {}
                choices = response.get("choices") or []
                row["generation_finish_reason"] = response.get("finish_reason") or (choices[0].get("finish_reason") if choices else None)
                if "usage" not in row and isinstance(receipt.get("response"), dict):
                    row["usage"] = receipt["response"].get("usage")
            row["elapsed_seconds"] = time.perf_counter() - started
            self.model_calls.append(row)
            self._event({"kind": "model", "data": row})

    def turn(self, incoming):
        if self.stop_reason:
            raise RuntimeError("Session is terminated")
        if self.steps >= self.max_steps:
            self.stop_reason = "STEP_BUDGET"
            raise RuntimeError("Step budget reached")
        self.steps += 1
        self._event({"kind": "incoming", "data": incoming.model_dump(mode="json", exclude={"raw_data"})})
        try:
            reply, self.state = self.agent.generate_next_message(incoming, self.state)
        except Exception:
            self.stop_reason = self.stop_reason or "AGENT_ERROR"
            raise
        self._event({"kind": "assistant", "data": reply.model_dump(mode="json", exclude={"raw_data"})})
        return reply

    def execute(self, call, fault=None):
        """No write retry. Read retries require a fresh model decision and are bounded."""
        if self.stop_reason:
            raise RuntimeError("Session is terminated")
        if self.variant == "controlled":
            issued = self.state.issued_calls.get(call.id)
            if issued is None or issued != call or any(e["call"]["id"] == call.id for e in self.executions):
                raise ValueError("Unbound, altered or already executed tool call")
        key = canonical({"name": call.name, "arguments": call.arguments})
        failure_arguments = deepcopy(call.arguments)
        if call.name == "calculate" and isinstance(failure_arguments.get("expression"), str):
            failure_arguments["expression"] = "".join(failure_arguments["expression"].split())
        failure_key = canonical({"name": call.name, "arguments": failure_arguments})
        self.counts[key] += 1
        before = self.env.tools.db.model_dump(mode="json")
        row = {"call": call.model_dump(mode="json"), "message_index": len(self.state.messages) - 1,
               "occurrence": self.counts[key], "fault": fault, "fault_applied": False,
               "before": before, "executed": False}
        started = time.perf_counter()
        error = None
        if self.variant == "controlled" and call.name in self.agent.supported_writes:
            plan = next(p for p in self.state.plans if p.call_id == call.id)
            check = ToolCall(id=call.id + "-precheck", name="get_order_details",
                             arguments={"order_id": call.arguments["order_id"]})
            row["precheck"] = {"call": check.model_dump(mode="json")}
            observed = self._checked_response(check, row["precheck"])
            row["precheck"]["result"] = observed.model_dump(mode="json")
            try:
                if observed.error or not order_matches(json.loads(observed.content), json.loads(plan.preview_json)["before_order"]):
                    error = "Order changed after confirmation; write was not executed"
            except (ValueError, TypeError):
                error = "Could not verify current order before execution"
            if self.reliability_harness and not error and call.name == "modify_pending_order_items":
                # Refresh monetary facts before committing the already-approved quote.
                from goalbench._vendor.agent.aftersales import preview_aftersales
                from goalbench._vendor.agent.reliability import check_goal
                row["financial_prechecks"] = []
                try:
                    approved = json.loads(plan.preview_json)
                    order = json.loads(observed.content)
                    products = {}
                    queries = [("get_user_details", {"user_id": approved["user_id"]})]
                    queries += [("get_product_details", {"product_id": pid}) for pid in sorted({
                        i["product_id"] for i in order["items"] if i["item_id"] in call.arguments["item_ids"]})]
                    users = {}
                    for ordinal, (name, args) in enumerate(queries):
                        query = ToolCall(id=f"{call.id}-financial-{ordinal}", name=name, arguments=args)
                        proof = {"call": query.model_dump(mode="json")}
                        row["financial_prechecks"].append(proof)
                        current = self._checked_response(query, proof)
                        proof["result"] = current.model_dump(mode="json")
                        if current.error:
                            raise ValueError("Financial evidence unavailable")
                        payload = json.loads(current.content)
                        if name == "get_user_details":
                            users[approved["user_id"]] = payload
                        else:
                            products[args["product_id"]] = payload
                    fresh = preview_aftersales(call.name, call.arguments, user_id=approved["user_id"],
                                              orders={order["order_id"]: order}, users=users, products=products)
                    goal = check_goal(self.state.cheapest_goal, call.arguments, {order["order_id"]: order}, products)
                    if goal:
                        fresh["quote"]["cheapest_goal_evidence"] = goal
                    if canonical(fresh) != canonical(approved):
                        raise ValueError("Financial quote changed")
                except (ValueError, TypeError, KeyError):
                    error = "Financial facts changed or could not be verified; obtain a fresh quote and confirmation"
            if self.reliability_harness and error:
                plan.execution_prevented = True
        if call.name in READ_TOOLS and self.counts[key] > self.max_same_read:
            error, self.stop_reason = "Read repetition budget reached", "REPEATED_READ_LIMIT"
        elif fault == "timeout_before":
            error = "Tool response timed out; execution outcome unknown"
            row["fault_applied"] = True
        if self.reliability_harness and failure_key in self.failed_calls:
            error = self.failed_calls[failure_key]["feedback"]
            row["duplicate_failure_blocked"] = True
        if error:
            result = ToolMessage(role="tool", id=call.id, name=call.name, content=error, error=True)
        elif fault == "empty":
            row["fault_applied"] = True
            result = ToolMessage(role="tool", id=call.id, name=call.name, content="null")
        else:
            try:
                result = self.env.get_response(call)
                row["executed"] = True
                row["underlying_result"] = result.model_dump(mode="json")
            except Exception as exc:
                row["underlying_error_type"] = type(exc).__name__
                result = ToolMessage(role="tool", id=call.id, name=call.name,
                                     content=f"Tool exception: {type(exc).__name__}; outcome unknown", error=True)
            if fault == "timeout_after":
                row["fault_applied"] = True
                result = ToolMessage(role="tool", id=call.id, name=call.name,
                                     content="Tool response timed out; execution outcome unknown", error=True)
        validated = validate_read_response(call, result)
        if validated is not result:
            row["transport_result"] = result.model_dump(mode="json")
            row["response_validation"] = "INVALID_STRUCTURED_READ"
            result = validated
        # Agent sees only a public order read-back, never this evaluator's full DB snapshot.
        if self.variant == "controlled" and call.name in self.agent.supported_writes and not result.error:
            check = ToolCall(id=call.id + "-readback", name="get_order_details",
                             arguments={"order_id": call.arguments["order_id"]})
            row["readback"] = {"call": check.model_dump(mode="json")}
            observed = self._checked_response(check, row["readback"])
            row["readback"]["result"] = observed.model_dump(mode="json")
            try:
                matches = not observed.error and order_matches(json.loads(result.content), json.loads(observed.content))
            except (ValueError, TypeError):
                matches = False
            if not matches:
                result = ToolMessage(role="tool", id=call.id, name=call.name,
                                     content="Write return and public read-back disagree; outcome unknown", error=True)
        row.update(result=result.model_dump(mode="json"), after=self.env.tools.db.model_dump(mode="json"),
                   elapsed_seconds=time.perf_counter() - started)
        if self.reliability_harness:
            from goalbench._vendor.agent.reliability import error_recovery
            recovery = self.failed_calls.get(failure_key) or error_recovery(call, result)
            if recovery:
                row["recovery"] = recovery
                if recovery["retry"] == "CHANGED_PROPOSAL_ONLY":
                    self.failed_calls[failure_key] = recovery
                    result = result.model_copy(update={"content": (result.content or "") + "\nHost recovery guidance: " + recovery["feedback"]})
                    row["result"] = result.model_dump(mode="json")
        self.executions.append(row)
        self._event({"kind": "execution", "data": row})
        return result

    def _checked_response(self, call, evidence):
        try:
            observed = self.env.get_response(call)
            validated = validate_read_response(call, observed)
            if validated is not observed:
                evidence.update(transport_result=observed.model_dump(mode="json"),
                                response_validation="INVALID_STRUCTURED_READ")
            return validated
        except Exception as exc:
            return ToolMessage(role="tool", id=call.id, error=True,
                               content=f"Verification failed: {type(exc).__name__}; outcome unverified")

    def record(self, reason="USER_STOP"):
        value = self.state.model_dump(mode="json", exclude={"system_messages"})
        usages = [c.get("usage") for c in self.model_calls]
        tokens = (sum(u["total_tokens"] for u in usages)
                  if usages and all(isinstance(u, dict) and isinstance(u.get("total_tokens"), int) for u in usages) else None)
        costs = [c.get("cost") for c in self.model_calls]
        money = sum(costs) if costs and all(isinstance(c, (int, float)) for c in costs) else None
        value.update(schema_version="aftersales-episode-v1", run_id=self.run_id, episode_id=self.run_id,
                     task_id=self.task_id, usage_role="DEVELOPMENT", source_split="UNKNOWN",
                     variant=self.variant, model=self.model, sampling=self.llm_args,
                     guard_mode="ENFORCE" if self.variant == "controlled" else "OFF",
                     system_policy=self.agent.system_prompt, tools=[t.openai_schema for t in self.env.get_tools()],
                     model_calls=self.model_calls, executions=self.executions,
                     initial_state=self.before, final_state=self.env.tools.db.model_dump(mode="json"),
                     completion={"stop_reason": self.stop_reason or reason,
                                 "turn_end_is_task_success": False,
                                 "pending_calls": len(getattr(self.state, "issued_calls", {})),
                                 "verified_writes": sum(p.status == "SUCCEEDED" for p in getattr(self.state, "plans", [])),
                                 "unknown_writes": sum(p.status == "UNKNOWN" for p in getattr(self.state, "plans", []))},
                     reliability_harness={"enabled": self.reliability_harness, "version": "retail-reliability-v1",
                                          "events": self.harness_events, "empty_repairs": self.empty_repairs},
                     cost={"elapsed_seconds": time.perf_counter() - self.started,
                           "model_calls": len(self.model_calls), "tool_attempts": len(self.executions),
                           "readback_calls": sum("readback" in r for r in self.executions),
                           "precheck_calls": sum("precheck" in r for r in self.executions),
                           "financial_precheck_calls": sum(len(r.get("financial_prechecks", [])) for r in self.executions),
                           "tokens": tokens, "money": money})
        if getattr(self.backend, "inference_mode", None) == "RECORDED_REPLAY":
            value.update(inference_mode="RECORDED_REPLAY", source_episode_sha256=self.backend.source_sha256,
                         new_model_calls=0, training_release_allowed=False)
        return deepcopy(value)

    def checkpoint(self, path, model_config_hash):
        if self.variant != "controlled" or self.state.issued_calls:
            raise ValueError("Pause only a controlled session with no in-flight tool call")
        payload = {"schema": "aftersales-session-v1", "model_config_hash": model_config_hash,
                   "source_binding": provenance({}, scope="agent")["sources_sha256"],
                   "state": self.state.model_dump(mode="json"), "record": self.record("SESSION_PAUSED"),
                   "counts": dict(self.counts), "steps": self.steps,
                   "max_steps": self.max_steps, "max_same_read": self.max_same_read,
                   "failed_calls": self.failed_calls, "reliability_harness": self.reliability_harness}
        save(path, {"payload": payload, "sha256": digest(payload)})

    @classmethod
    def restore(cls, path, model_config_hash, *, proposer=None, journal=None):
        from tau2.domains.retail.data_model import RetailDB
        from goalbench._vendor.agent.stateful import StatefulRetailState
        envelope = json.loads(Path(path).read_text(encoding="utf-8"))
        payload = envelope["payload"]
        if envelope["sha256"] != digest(payload) or payload["model_config_hash"] != model_config_hash:
            raise ValueError("Session/config binding mismatch")
        if payload["source_binding"] != provenance({}, scope="agent")["sources_sha256"]:
            raise ValueError("Session source code changed")
        state = StatefulRetailState.model_validate(payload["state"])
        if state.issued_calls:
            raise ValueError("Cannot restore an in-flight write")
        record = payload["record"]
        env = extension_environment()
        env.tools.db = RetailDB.model_validate(record["final_state"])
        session = cls(env, task_id=record["task_id"], proposer=proposer, model=record["model"],
                      llm_args=record["sampling"], max_steps=payload["max_steps"],
                      max_same_read=payload["max_same_read"], journal=journal,
                      reliability_harness=payload.get("reliability_harness", False))
        session.state, session.run_id = state, record["run_id"]
        session.before = record["initial_state"]
        session.executions, session.model_calls = record["executions"], record["model_calls"]
        session.counts, session.steps = Counter(payload["counts"]), payload["steps"]
        session.failed_calls = payload.get("failed_calls", {})
        session.harness_events = record.get("reliability_harness", {}).get("events", [])
        session.empty_repairs = record.get("reliability_harness", {}).get("empty_repairs", 0)
        session.stop_reason = record["completion"]["stop_reason"] if record["completion"]["stop_reason"] != "SESSION_PAUSED" else None
        session.started -= record["cost"]["elapsed_seconds"]
        return session


class ScriptedProposer:
    """Explicit fault-probe source, not a model or a learned policy."""
    def __init__(self):
        self.next = None
        self.ordinal = 0

    def __call__(self, **kwargs):
        if self.next is None:
            raise AssertionError("Probe must supply a proposal")
        self.ordinal += 1
        result = self.next.model_copy(deep=True)
        for call in result.tool_calls or []:
            call.id = f"probe-{self.ordinal}"
        return result


def action(name, **arguments):
    return AssistantMessage(role="assistant", tool_calls=[ToolCall(id="proposal", name=name, arguments=arguments)])
