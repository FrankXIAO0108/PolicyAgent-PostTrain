"""Same business implementation behind local calls or a real stdio MCP connection."""
import json
import os
from pathlib import Path
import secrets
import sys
import time

from tau2.data_model.message import ToolMessage
from tau2.domains.retail.data_model import RetailDB

from agent.cases.storage import Database
from agent.mcp_retail.business import RetailBusiness, WRITES, signature
from agent.mcp_retail.client import MCPClient
from agent.policy.runtime import SearchTool, OperationTool
from contracts.consent import is_exact_confirmation
from contracts.provenance import digest, save


class ToolEnvironment:
    def __init__(self, env, principal, corpus, retriever, directory, transport="local", mode="full", method="bm25", embedding=None):
        if transport not in {"local", "mcp"} or mode not in {"full", "rag"}:
            raise ValueError("Invalid policy/transport mode")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.env, self.tools = env, env.tools
        self.principal, self.corpus, self.mode = principal, corpus, mode
        self.transport, self.records, self.controller = transport, [], None
        self.key = secrets.token_hex(32)
        self.path = directory / "business.sqlite3"
        self.store = Database(self.path)
        initial = env.tools.db.model_dump(mode="json")
        self.business, self.client = None, None
        if transport == "local":
            self.business = RetailBusiness(self.path, initial, principal, self.key, retriever, method)
            self.discovered = self.business.schemas()
        else:
            fixture = directory / "fixture.json"
            save(fixture, {"db": initial, "principal": principal})
            child_env = {"RETAIL_MCP_FIXTURE": str(fixture.resolve()), "RETAIL_MCP_STORE": str(self.path.resolve()),
                         "RETAIL_CONTROL_KEY": self.key, "RETAIL_POLICY_METHOD": method,
                         "POLICYAGENT_TAU2_ROOT": os.environ.get("POLICYAGENT_TAU2_ROOT", ""), "PYTHONUTF8": "1"}
            if embedding:
                child_env.update(POLICY_EMBEDDING_PYTHON=embedding["python"], POLICY_EMBEDDING_MODEL=embedding["model"])
            self.client = MCPClient(sys.executable, child_env, directory, timeout=120 if method == "dense" else 40)
            self.discovered = self.client.discovered["tools"]
        available = {t["name"] for t in self.discovered}
        if not {"get_order_details", "get_user_details", "return_delivered_order_items", "search_policy", "operation_status"} <= available:
            raise ValueError("Required discovered MCP business capabilities are absent")
        self.available = available

    def get_tools(self):
        # Transport-only consent fields are never part of the model's tool schema.
        return [t for t in self.env.get_tools() if t.name in self.available] + [SearchTool(), OperationTool()]

    def get_policy(self):
        return self.corpus["full_tau2_policy"] if self.mode == "full" else "Retrieve policy clauses with search_policy. Do not infer a policy from missing evidence."

    def get_response(self, call):
        args = dict(call.arguments)
        if call.name not in {"search_policy", "operation_status"}:
            args["_call_id"] = call.id
        if call.name in WRITES:
            state = self.controller.state if self.controller else None
            plan = next((p for p in state.plans if p.call_id == call.id and p.status == "SUBMITTED"), None) if state else None
            if plan is None or state.issued_calls.get(call.id) != call or plan.confirmation_message_index is None:
                return ToolMessage(role="tool", id=call.id, name=call.name, error=True, content="No controller-bound confirmation; write not executed")
            message = state.messages[plan.confirmation_message_index]
            if message.role != "user" or not is_exact_confirmation(message.content):
                raise ValueError("Consent must come from actual user history")
            payload = {"principal": self.principal, "tool": call.name, "arguments": call.arguments, "command_id": call.id,
                       "corpus_sha256": self.corpus["sha256"],
                       "user_text": message.content, "confirmation_message_index": plan.confirmation_message_index,
                       "plan_version": plan.version, "order_sha256": digest(json.loads(plan.preview_json)["before_order"]),
                       "expires_at": time.time() + 120}
            args["_control"] = {"payload": payload, "signature": signature(self.key, payload)}
        started = time.perf_counter()
        try:
            result = self.client.call(call.name, args) if self.client else self.business.call(call.name, args)
        except (TimeoutError, RuntimeError):
            result = {"content": "Tool transport failed; result unknown. Do not blindly repeat writes.", "error": True,
                      "execution_state": "UNKNOWN", "error_code": "TRANSPORT_UNKNOWN"}
        with self.store.tx() as db:
            snapshot = self.store.get(db, "state", "retail")
            if snapshot:
                self.env.tools.db = RetailDB.model_validate(snapshot["db"])
        if call.name in WRITES and result.get("execution_state") == "NOT_EXECUTED" and self.controller:
            plan.execution_prevented = True
        self.records.append({"tool": call.name, "arguments": call.arguments, "call_id": call.id,
                             "transport": self.transport, "elapsed_seconds": time.perf_counter() - started,
                             "result": result})
        return ToolMessage(role="tool", id=call.id, name=call.name, content=result["content"], error=result["error"])

    def execution_metadata(self, call_id):
        record = next((r for r in reversed(self.records) if r["call_id"] == call_id), None)
        if not record:
            return {}
        return {k:record["result"].get(k) for k in ["execution_state", "error_code", "native_invoked", "receipt_reused"]}

    def close(self):
        if self.client:
            self.client.close()
