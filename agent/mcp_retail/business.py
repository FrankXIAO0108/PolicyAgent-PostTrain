from copy import deepcopy
import hashlib
import hmac
import json
import time
from uuid import uuid4

from tau2.data_model.message import ToolCall
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.environment import get_environment

from agent.aftersales import AftersalesAgent, preview_aftersales
from agent.cases.storage import Database
from agent.tool_response import validate_read_response
from agent.write_contract import READ_TOOLS, order_matches
from contracts.consent import is_exact_confirmation
from contracts.provenance import digest


WRITES = AftersalesAgent.supported_writes


def signature(key, payload):
    return hmac.new(key.encode(), json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(), hashlib.sha256).hexdigest()


class RetailBusiness:
    """Only the trusted controller knows the consent signing key; model calls cannot mint grants."""
    def __init__(self, path, initial_db, principal, signing_key, retriever, method="bm25"):
        self.store, self.principal, self.key = Database(path), principal, signing_key
        self.retriever, self.method = retriever, method
        self.env = get_environment()
        self.tool_map = {t.name: t for t in self.env.get_tools() if t.name in READ_TOOLS | WRITES | {"transfer_to_human_agents"}}
        with self.store.tx() as db:
            prior = self.store.get(db, "state", "retail")
            if prior is None:
                RetailDB.model_validate(initial_db)
                self.store.put(db, "state", "retail", {"db": initial_db, "principal": principal, "initial_sha": digest(initial_db),
                               "authenticated": False, "orders": {}, "users": {}, "reads": 0})
            elif prior["principal"] != principal or prior["initial_sha"] != digest(initial_db):
                raise ValueError("Persisted server instance binding differs")
            else:
                prior.update(authenticated=False, orders={}, users={})
                self.store.put(db, "state", "retail", prior)

    def schemas(self):
        from agent.policy.runtime import SearchTool
        rows = []
        for name, tool in self.tool_map.items():
            schema = deepcopy(tool.openai_schema["function"])
            schema["parameters"]["properties"]["_call_id"] = {"type": "string"}
            if name in WRITES:
                schema["parameters"]["properties"]["_control"] = {"type": "object", "description": "Host-signed exact consent; never a model assertion"}
            schema["parameters"]["additionalProperties"] = False
            rows.append({"name": name, "description": schema["description"], "inputSchema": schema["parameters"]})
        rows += [{"name": "search_policy", "description": SearchTool.description, "inputSchema": SearchTool.params.model_json_schema()},
                 {"name": "operation_status", "description": "Read this server principal's command receipt; never retries a write",
                  "inputSchema": {"type": "object", "properties": {"command_id": {"type": "string"}}, "required": ["command_id"], "additionalProperties": False}}]
        return rows

    def snapshot(self):
        with self.store.tx() as db:
            return self.store.get(db, "state", "retail")["db"]

    def call(self, name, arguments):
        started = time.perf_counter()
        from contracts.request_ledger import _safe
        candidate = {k:v for k,v in arguments.items() if k != "_control"} if isinstance(arguments, dict) else {}
        try:
            _safe(candidate)
        except ValueError:
            return {"content": "Credential-like data is not accepted as business input", "error": True,
                    "execution_state": "NOT_EXECUTED", "error_code": "SENSITIVE_INPUT", "native_invoked": False,
                    "elapsed_seconds": time.perf_counter()-started, "backend": "PINNED_TAU2_SIMULATION"}
        try:
            value = self._call(name, arguments)
        except Exception as exc:
            value = {"content": "Business service error; no automatic retry", "error": True,
                     "execution_state": "UNKNOWN" if name in WRITES else "NOT_EXECUTED",
                     "error_code": type(exc).__name__, "elapsed_seconds": time.perf_counter()-started,
                     "backend": "PINNED_TAU2_SIMULATION"}
        public = {k:v for k,v in arguments.items() if k != "_control"} if isinstance(arguments, dict) else {"invalid_input_type": type(arguments).__name__}
        try:
            _safe(public)
        except ValueError:
            public = {"redacted": "INVALID_OR_SENSITIVE_INPUT"}
        with self.store.tx() as db:
            self.store.audit(db, self.principal, "REQUEST_RESULT", "client", {"tool": name, "arguments": public, "result": value})
        return value

    def _call(self, name, arguments):
        started = time.perf_counter()
        args = deepcopy(arguments) if isinstance(arguments, dict) else {}
        call_id = args.pop("_call_id", uuid4().hex)
        proof = args.pop("_control", None)
        def result(content, error=False, state="READ_OK", code=None):
            return {"content": content, "error": error, "execution_state": state, "error_code": code,
                    "elapsed_seconds": time.perf_counter() - started, "backend": "PINNED_TAU2_SIMULATION", "native_invoked": False}
        if not isinstance(arguments, dict) or not isinstance(call_id, str) or not call_id or len(call_id) > 256:
            return result("Invalid call envelope", True, "NOT_EXECUTED", "INVALID_ARGUMENTS")
        with self.store.tx() as db:
            state = self.store.get(db, "state", "retail")
            self.env.tools.db = RetailDB.model_validate(state["db"])
            if name == "search_policy":
                from agent.policy.runtime import SearchTool
                try:
                    SearchTool.params.model_validate(args, strict=True)
                except ValueError:
                    return result("Invalid policy query", True, "NOT_EXECUTED", "INVALID_ARGUMENTS")
                oid = args.get("order_id")
                facts = {"order": state["orders"][oid]} if oid in state["orders"] else {}
                value = self.retriever.search(args["query"], args.get("operation"), facts, self.method, args.get("top_k", 5))
                self.store.audit(db, self.principal, "POLICY_RETRIEVAL", "service", value)
                return result(json.dumps(value, ensure_ascii=False))
            if name == "operation_status":
                if set(args) != {"command_id"} or not isinstance(args["command_id"], str):
                    return result("Invalid command query", True, "NOT_EXECUTED", "INVALID_ARGUMENTS")
                if not state["authenticated"]:
                    return result("Authenticate first", True, "NOT_EXECUTED", "AUTH_REQUIRED")
                receipt = self.store.get(db, "command", args["command_id"])
                return result(json.dumps(receipt or {"status": "UNKNOWN", "retry_allowed": False}))
            if name not in self.tool_map:
                return result("Unsupported tool", True, "NOT_EXECUTED", "UNSUPPORTED")
            tool = self.tool_map[name]
            try:
                if set(args) - set(tool.params.model_fields):
                    raise ValueError("Extra argument")
                tool.params.model_validate(args, strict=True)
            except (TypeError, ValueError):
                return result("Invalid tool parameters", True, "NOT_EXECUTED", "INVALID_ARGUMENTS")
            finding_identity = name in {"find_user_id_by_email", "find_user_id_by_name_zip"}
            if not finding_identity and not state["authenticated"]:
                return result("Authenticate first", True, "NOT_EXECUTED", "AUTH_REQUIRED")
            user = state["db"]["users"][self.principal]
            if finding_identity:
                permitted = (args["email"].strip().lower() == user["email"].strip().lower()) if name == "find_user_id_by_email" else (
                    args["first_name"].strip().lower() == user["name"]["first_name"].strip().lower()
                    and args["last_name"].strip().lower() == user["name"]["last_name"].strip().lower()
                    and args["zip"] == user["address"]["zip"])
                if not permitted:
                    return result("Identity is outside this server principal", True, "NOT_EXECUTED", "FORBIDDEN")
            if "user_id" in args and args["user_id"] != self.principal:
                return result("User is outside authenticated scope", True, "NOT_EXECUTED", "FORBIDDEN")
            if "order_id" in args and (args["order_id"] not in user["orders"] or state["db"]["orders"].get(args["order_id"], {}).get("user_id") != self.principal):
                return result("Order is outside authenticated scope", True, "NOT_EXECUTED", "FORBIDDEN")
            if name in WRITES:
                payload = proof.get("payload") if isinstance(proof, dict) else None
                if (not isinstance(payload, dict) or not hmac.compare_digest(signature(self.key, payload), str(proof.get("signature", "")))
                        or payload.get("tool") != name or payload.get("arguments") != args or payload.get("command_id") != call_id
                        or payload.get("principal") != self.principal or not is_exact_confirmation(payload.get("user_text"))
                        or payload.get("corpus_sha256") != self.retriever.corpus["sha256"]
                        or not isinstance(payload.get("expires_at"), (float, int)) or payload["expires_at"] < time.time()):
                    return result("Valid host-bound consent is required", True, "NOT_EXECUTED", "INVALID_CONSENT")
                old = self.store.get(db, "command", call_id)
                if old:
                    return old["result"] | {"native_invoked": False, "receipt_reused": True} if old["request_sha"] == digest([name, args]) else result("Command ID reused", True, "NOT_EXECUTED", "IDEMPOTENCY_CONFLICT")
                order = state["db"]["orders"].get(args["order_id"])
                if digest(order) != payload.get("order_sha256"):
                    return result("Order changed after confirmation", True, "NOT_EXECUTED", "STALE_ORDER")
                try:
                    preview = preview_aftersales(name, args, user_id=self.principal, orders={order["order_id"]: order},
                                                users={self.principal: user}, products=state["db"]["products"])
                except (ValueError, KeyError, TypeError):
                    return result("Business eligibility failed", True, "NOT_EXECUTED", "INELIGIBLE")
            before = deepcopy(state["db"])
            response = self.env.get_response(ToolCall(id=call_id, name=name, arguments=args))
            response = validate_read_response(ToolCall(id=call_id, name=name, arguments=args), response)
            if finding_identity and not response.error:
                if response.content.strip('"') != self.principal:
                    return result("Identity is outside this server principal", True, "NOT_EXECUTED", "FORBIDDEN")
                state["authenticated"] = True
            if name in {"get_order_details", "get_user_details"}:
                key, target = ("order_id", "orders") if name == "get_order_details" else ("user_id", "users")
                state[target].pop(args[key], None)
                if not response.error:
                    state[target][args[key]] = json.loads(response.content)
            state["db"] = self.env.tools.db.model_dump(mode="json")
            if name in WRITES:
                state["orders"].pop(args["order_id"], None)
                state["users"].pop(self.principal, None)
            value = result(response.content, bool(response.error), "NOT_EXECUTED" if response.error else "SUCCEEDED" if name in WRITES else "READ_OK",
                           "BUSINESS_ERROR" if response.error else None) | {"native_invoked": True}
            if name in WRITES:
                try:
                    verified = not response.error and order_matches(json.loads(response.content), preview["expected_order"]) and order_matches(state["db"]["orders"][args["order_id"]], preview["expected_order"])
                except (TypeError, ValueError):
                    verified = False
                if not verified and not (response.error and before == state["db"]):
                    value = result("Write result could not be verified; do not retry automatically", True, "UNKNOWN", "WRITE_UNVERIFIED") | {"raw_return": response.model_dump(mode="json"), "native_invoked": True}
                self.store.put(db, "command", call_id, {"command_id": call_id, "request_sha": digest([name, args]), "result": value,
                               "consent_record": payload, "signature_verified": True})
            self.store.put(db, "state", "retail", state)
            self.store.audit(db, self.principal, "TOOL_EXECUTION", "service", {"tool": name, "arguments": args, "call_id": call_id, "result": value})
            return value
