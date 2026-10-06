"""Persistent case orchestration: customer consent is separate from model proposals."""
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import re
from uuid import uuid4

from agent.cases.policy import ACTIONS, ISSUES, eligibility, validate_policy
from agent.cases.storage import Database, CaseError
from contracts.provenance import digest
from contracts.consent import is_exact_confirmation


@dataclass(frozen=True)
class Principal:
    tenant: str
    account: str
    role: str = "customer"

    def label(self):
        return f"{self.tenant}/{self.role}/{self.account}"


EDITABLE = {"APPLICATION", "NEEDS_INFORMATION", "NEEDS_EVIDENCE", "WAITING_CONFIRMATION"}


def clean(text):
    return re.sub(r"(?i)(?:sk-[a-z0-9_-]{12,}|Bearer\s+\S+)", "[REDACTED]", str(text))[:6000]


class CaseService:
    def __init__(self, path, backend, policy, clock=None):
        self.db, self.backend = Database(path), backend
        self.default_policy = validate_policy(policy)
        self.clock = clock or (lambda: datetime.now(timezone.utc).timestamp())

    def _case(self, db, principal, case_id):
        case = self.db.get(db, "case", case_id)
        if (not case or case["tenant"] != principal.tenant
                or principal.role == "customer" and case["owner"] != principal.account):
            raise CaseError("NOT_FOUND", "Case not found")
        return case

    def _session(self, db, principal, session_id):
        s = self.db.get(db, "session", session_id)
        if not s or (s["tenant"], s["owner"]) != (principal.tenant, principal.account) or principal.role != "customer":
            raise CaseError("NOT_FOUND", "Session not found")
        return s

    @staticmethod
    def _role(principal, role):
        if principal.role != role:
            raise CaseError("FORBIDDEN", "Role is not authorized for this operation")

    @staticmethod
    def _version(case, version):
        if type(version) is not int or case["version"] != version:
            raise CaseError("STALE_CASE", "Case changed; refresh before acting")

    def _save(self, db, case, actor, kind, data):
        case["version"] += 1
        self.db.put(db, "case", case["case_id"], case)
        self.db.audit(db, case["case_id"], kind, actor.label(), data | {"case_version": case["version"], "state": case["state"]})
        notice_id = f"{case['case_id']}:{case['version']}"
        self.db.put(db, "notice", notice_id, {"notice_id": notice_id, "tenant": case["tenant"], "owner": case["owner"],
                    "case_id": case["case_id"], "case_version": case["version"], "text": status_text(case), "read": False})

    def _policy(self, db, tenant):
        current = self.db.get(db, "policy", tenant)
        if current is None:
            current = self.default_policy
            key = digest([tenant, current["version"]])
            historical = self.db.get(db, "policy_history", key)
            if historical is not None and digest(historical) != digest(current):
                raise CaseError("POLICY_VERSION_REUSED", "Stored policy version differs from bootstrap configuration")
            self.db.put(db, "policy", tenant, current)
            self.db.put(db, "policy_history", key, current)
        return current

    def policy(self, principal):
        with self.db.tx() as db:
            return self._policy(db, principal.tenant)

    def update_policy(self, principal, value):
        self._role(principal, "admin")
        value = validate_policy(value)
        with self.db.tx() as db:
            old = self._policy(db, principal.tenant)
            if old["version"] == value["version"]:
                raise CaseError("POLICY_VERSION_REUSED", "Updates require a new version")
            key = digest([principal.tenant, value["version"]])
            if self.db.get(db, "policy_history", key):
                raise CaseError("POLICY_VERSION_REUSED", "Published versions are immutable")
            self.db.put(db, "policy_history", digest([principal.tenant, old["version"]]), old)
            self.db.put(db, "policy_history", key, value)
            self.db.put(db, "policy", principal.tenant, value)
        return value

    def new_session(self, principal):
        self._role(principal, "customer")
        value = {"session_id": uuid4().hex, "tenant": principal.tenant, "owner": principal.account,
                 "cases": [], "active_case": None, "presented_plan": None, "messages": []}
        with self.db.tx() as db:
            self.db.put(db, "session", value["session_id"], value)
        return value

    def session(self, principal, session_id):
        with self.db.tx() as db:
            return self._session(db, principal, session_id)

    def order(self, principal, order_id):
        order = self.backend.order(principal.tenant, order_id)
        if principal.role == "customer" and order["owner"] != principal.account:
            raise CaseError("NOT_FOUND", "Order not found")
        return order

    def create(self, principal, session_id, order_id, issue=None, action=None, item_id=None, target_item=None):
        self._role(principal, "customer")
        self.order(principal, order_id)
        if issue is not None and issue not in ISSUES or action is not None and action not in ACTIONS:
            raise CaseError("INVALID_REQUEST", "Unknown scenario or remedy")
        with self.db.tx() as db:
            s = self._session(db, principal, session_id)
            c = {"case_id": uuid4().hex, "tenant": principal.tenant, "owner": principal.account,
                 "order_id": order_id, "issue": issue, "action": action, "item_id": item_id,
                 "target_item": target_item, "state": "APPLICATION", "version": 0, "evidence": [],
                 "plan": None, "command_id": None, "operation": None, "handoff": None,
                 "facts": {}, "pending_information": [], "created_at": self.clock()}
            s["cases"].append(c["case_id"])
            s.update(active_case=c["case_id"], presented_plan=None)
            self.db.put(db, "session", session_id, s)
            self._save(db, c, principal, "APPLICATION", {"request": {k: c[k] for k in ["order_id", "issue", "action", "item_id", "target_item"]}})
        return c

    def get(self, principal, case_id):
        with self.db.tx() as db:
            return self._case(db, principal, case_id)

    def present(self, principal, session_id, case_id):
        with self.db.tx() as db:
            s = self._session(db, principal, session_id)
            c = self._case(db, principal, case_id)
            if case_id not in s["cases"]:
                s["cases"].append(case_id)
            s.update(active_case=case_id, presented_plan=c["plan"]["plan_id"] if c["state"] == "WAITING_CONFIRMATION" else None)
            self.db.put(db, "session", session_id, s)
            self.db.audit(db, case_id, "PRESENTED", principal.label(), {"session_id": session_id, "plan_id": s["presented_plan"]})
        return c

    def revise(self, principal, case_id, version, changes):
        self._role(principal, "customer")
        if not changes or set(changes) - {"issue", "action", "item_id", "target_item"}:
            raise CaseError("INVALID_REQUEST", "Unsupported change fields")
        if "issue" in changes and changes["issue"] not in ISSUES or "action" in changes and changes["action"] not in ACTIONS:
            raise CaseError("INVALID_REQUEST", "Unknown scenario or remedy")
        with self.db.tx() as db:
            c = self._case(db, principal, case_id)
            self._version(c, version)
            if c["state"] not in EDITABLE:
                raise CaseError("ALREADY_SUBMITTED", "Submitted or uncertain operations need reconciliation/human handling")
            c.update(changes)
            if c["action"] != "exchange":
                c["target_item"] = None
            c.update(state="APPLICATION", plan=None, pending_information=[])
            self._save(db, c, principal, "INTENT_REVISED", {"changes": changes, "consent_invalidated": True})
        return c

    def evidence(self, principal, case_id, version, mime, content_b64, note):
        self._role(principal, "customer")
        try:
            blob = base64.b64decode(content_b64, validate=True)
        except (ValueError, TypeError) as exc:
            raise CaseError("INVALID_EVIDENCE", "Invalid base64") from exc
        signatures = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}
        if not 0 < len(blob) <= 1024 * 1024 or mime not in signatures or not blob.startswith(signatures[mime]):
            raise CaseError("INVALID_EVIDENCE", "Only PNG/JPEG signature-checked files up to 1 MiB are accepted")
        with self.db.tx() as db:
            c = self._case(db, principal, case_id)
            self._version(c, version)
            if c["state"] not in EDITABLE | {"HUMAN_REVIEW"}:
                raise CaseError("INVALID_STATE", "Evidence cannot alter a submitted plan")
            e = {"evidence_id": uuid4().hex, "sha256": hashlib.sha256(blob).hexdigest(), "mime": mime,
                 "bytes": len(blob), "note": clean(note), "status": "SUBMITTED", "issue": c["issue"],
                 "order_id": c["order_id"], "item_id": c["item_id"],
                 "vision_analyzed": False, "reviewer": None}
            c["evidence"].append(e)
            c["plan"] = None
            if c["state"] != "HUMAN_REVIEW":
                c["state"] = "NEEDS_EVIDENCE"
            self.db.put(db, "attachment", e["evidence_id"], {"case_id": case_id, "base64": content_b64})
            self._save(db, c, principal, "EVIDENCE_SUBMITTED", {"evidence": e})
        return c

    def review_evidence(self, principal, case_id, version, evidence_id, verified, reason):
        self._role(principal, "staff")
        if type(verified) is not bool or not reason.strip():
            raise CaseError("INVALID_REQUEST", "Explicit human decision and reason required")
        with self.db.tx() as db:
            c = self._case(db, principal, case_id)
            self._version(c, version)
            if c["state"] not in EDITABLE | {"HUMAN_REVIEW"}:
                raise CaseError("INVALID_STATE", "Cannot change evidence for an executing case")
            e = next((e for e in c["evidence"] if e["evidence_id"] == evidence_id), None)
            if e is None:
                raise CaseError("NOT_FOUND", "Evidence not found")
            e.update(status="VERIFIED" if verified else "REJECTED", reviewer=principal.label(), reason=clean(reason))
            c["plan"] = None
            if c["state"] != "HUMAN_REVIEW":
                c["state"] = "APPLICATION" if verified else "NEEDS_EVIDENCE"
            self._save(db, c, principal, "EVIDENCE_REVIEWED", {"evidence": e})
        return c

    def _handoff(self, db, c, principal, reason):
        if c["handoff"] is None or c["handoff"]["status"] == "RESOLVED":
            if c["handoff"]:
                c.setdefault("handoff_history", []).append(c["handoff"])
            c["handoff"] = {"ticket_id": uuid4().hex, "reason": clean(reason), "status": "OPEN",
                            "request": {k: c[k] for k in ["order_id", "issue", "action", "item_id", "target_item"]},
                            "evidence": c["evidence"].copy(), "facts": c["facts"], "operation": c["operation"],
                            "unresolved": c["pending_information"] or [clean(reason)], "results": []}
        c.update(state="HUMAN_REVIEW", plan=None)
        self._save(db, c, principal, "HUMAN_HANDOFF", {"ticket": c["handoff"]})

    def handoff(self, principal, case_id, version, reason):
        if principal.role not in {"customer", "staff"}:
            raise CaseError("FORBIDDEN", "Unauthorized role")
        with self.db.tx() as db:
            c = self._case(db, principal, case_id)
            self._version(c, version)
            if c["state"] in {"COMPLETED", "CANCELLED"}:
                raise CaseError("INVALID_STATE", "Case is closed")
            self._handoff(db, c, principal, reason)
        return c

    def quote(self, principal, session_id, case_id, version):
        self._role(principal, "customer")
        with self.db.tx() as db:
            s = self._session(db, principal, session_id)
            c = self._case(db, principal, case_id)
            self._version(c, version)
            if c["state"] not in EDITABLE:
                raise CaseError("INVALID_STATE", "Case is not available for a new proposal")
            missing = [k for k in ["issue", "action", "item_id"] if not c[k]]
            if c["action"] == "exchange" and not c["target_item"]:
                missing.append("target_item")
            c["pending_information"] = missing
            if missing:
                c.update(state="NEEDS_INFORMATION", plan=None)
                self._save(db, c, principal, "CLARIFICATION", {"missing": missing})
                return c
            order = self.order(principal, c["order_id"])
            item = order["items"].get(c["item_id"])
            if item is None:
                raise CaseError("INVALID_REQUEST", "Item is not in this order")
            if not order.get("currency"):
                self._handoff(db, c, principal, "AUTHORITATIVE_CURRENCY_MISSING")
                return c
            policy = self._policy(db, principal.tenant)
            today = datetime.fromtimestamp(self.clock(), timezone.utc).date().isoformat()
            status, reason, binding = eligibility(policy, c, order, today)
            c["facts"] = {"order": order, "policy": binding, "checked_at": self.clock()}
            if status == "HUMAN_REVIEW":
                self._handoff(db, c, principal, reason)
                return c
            if status == "NEEDS_EVIDENCE":
                c.update(state=status, plan=None, pending_information=[reason])
                self._save(db, c, principal, "EVIDENCE_REQUIRED", {"policy": binding})
                return c
            if c["action"] == "exchange":
                target = order["variants"].get(c["target_item"])
                if not target or not target["available"] or target["product_id"] != item["product_id"] or target["price_cents"] != item["price_cents"]:
                    self._handoff(db, c, principal, "Replacement unavailable, different product or requires price adjustment")
                    return c
            amount = order["shipping_cents"] if c["action"] == "shipping_refund" else item["price_cents"] if c["action"] in {"refund_only", "return_refund"} else 0
            plan = {k: c[k] for k in ["tenant", "owner", "order_id", "issue", "action", "item_id", "target_item"]}
            plan.update(plan_id=uuid4().hex, order_revision=order["revision"], policy=binding,
                        amount_cents=amount, currency=order["currency"], refund_method=order["payment_method"], expires_at=self.clock() + 900,
                        evidence_sha256=[e["sha256"] for e in c["evidence"] if e["status"] == "VERIFIED"])
            c.update(state="WAITING_CONFIRMATION", plan=plan, pending_information=[])
            s.update(active_case=case_id, presented_plan=plan["plan_id"])
            if case_id not in s["cases"]:
                s["cases"].append(case_id)
            self.db.put(db, "session", session_id, s)
            self._save(db, c, principal, "PLAN_PRESENTED", {"session_id": session_id, "plan": plan})
        return c

    def confirm(self, principal, session_id, case_id, version, plan_id, request_id, text):
        self._role(principal, "customer")
        signature = digest([case_id, version, plan_id, text])
        request_key = digest([principal.tenant, principal.account, request_id])
        with self.db.tx() as db:
            s = self._session(db, principal, session_id)
            c = self._case(db, principal, case_id)
            duplicate = self.db.get(db, "confirmation", request_key)
            if duplicate:
                if duplicate["signature"] != signature:
                    raise CaseError("IDEMPOTENCY_CONFLICT", "Confirmation request ID reused")
                return c
            self._version(c, version)
            p = c["plan"]
            if c["state"] != "WAITING_CONFIRMATION" or not p or p["plan_id"] != plan_id or s["presented_plan"] != plan_id:
                raise CaseError("INVALID_CONSENT", "Only the currently presented exact plan may be confirmed")
            if not is_exact_confirmation(text):
                raise CaseError("INVALID_CONSENT", "A conditional or changed request is not exact confirmation")
            if self.clock() >= p["expires_at"] or digest(self._policy(db, principal.tenant)) != p["policy"]["sha256"]:
                raise CaseError("STALE_PLAN", "Plan expired or policy changed; request a new quote")
            latest_order = self.order(principal, c["order_id"])
            if latest_order["revision"] != p["order_revision"]:
                raise CaseError("STALE_ORDER", "Order changed; request a new quote")
            today = datetime.fromtimestamp(self.clock(), timezone.utc).date().isoformat()
            eligible, _, _ = eligibility(self._policy(db, principal.tenant), c, latest_order, today)
            if eligible != "ELIGIBLE":
                raise CaseError("STALE_PLAN", "Eligibility changed; request a new quote")
            command_id = uuid4().hex
            c.update(command_id=command_id, state="SUBMITTING")
            self.db.put(db, "command", command_id, {"case_id": case_id, "plan": p, "status": "PENDING"})
            self.db.put(db, "confirmation", request_key, {"signature": signature, "command_id": command_id})
            self._save(db, c, principal, "CONFIRMED_AND_DISPATCH_PENDING", {"session_id": session_id, "plan_id": plan_id, "command_id": command_id, "user_text": text})
        # No DB transaction is held across an external write. PENDING is durable first.
        try:
            operation = self.backend.execute(command_id, p)
        except TimeoutError:
            with self.db.tx() as db:
                c = self._case(db, principal, case_id)
                if c["state"] == "SUBMITTING":
                    c["state"] = "UNKNOWN"
                self._save(db, c, principal, "WRITE_UNKNOWN", {"command_id": command_id, "retry": "FORBIDDEN"})
            return c
        except CaseError as exc:
            with self.db.tx() as db:
                c = self._case(db, principal, case_id)
                c.update(state="HUMAN_REVIEW" if c["state"] == "HUMAN_REVIEW" else "APPLICATION", plan=None, command_id=None)
                self.db.put(db, "command", command_id, {"case_id": case_id, "plan": p, "status": "NOT_EXECUTED", "error": exc.code})
                self._save(db, c, principal, "WRITE_PREVENTED", {"command_id": command_id, "error": exc.code})
            return c
        return self._apply_operation(principal, case_id, operation, "SUBMISSION_RECEIPT")

    def _apply_operation(self, principal, case_id, operation, kind):
        with self.db.tx() as db:
            c = self._case(db, principal, case_id)
            if not operation or operation["command_id"] != c["command_id"]:
                raise CaseError("UNBOUND_RESULT", "Operation is not bound to case")
            previous_sequence = c["operation"]["sequence"] if c["operation"] else -1
            if operation["sequence"] < previous_sequence:
                return c
            if c["operation"] == operation:
                return c
            c["operation"] = operation
            if c["state"] != "HUMAN_REVIEW":
                c["state"] = operation["state"]
            self.db.put(db, "command", operation["command_id"], {"case_id": case_id, "plan": operation["plan"], "status": "ACKNOWLEDGED"})
            if operation["state"] == "HUMAN_REVIEW" and (c["handoff"] is None or c["handoff"]["status"] == "RESOLVED"):
                self._handoff(db, c, principal, "MERCHANT_INSPECTION_REJECTED")
                return c
            self._save(db, c, principal, kind, {"operation": operation})
        return c

    def reconcile(self, principal, case_id):
        c = self.get(principal, case_id)
        if not c["command_id"]:
            raise CaseError("INVALID_STATE", "No operation to reconcile")
        operation = self.backend.lookup(c["command_id"])
        if operation is None:
            # Absence in one lookup is not proof that an earlier dispatch cannot still arrive.
            with self.db.tx() as db:
                c = self._case(db, principal, case_id)
                self.db.audit(db, case_id, "RECONCILIATION_UNRESOLVED", principal.label(), {"command_id": c["command_id"], "automatic_retry": False})
            return c
        return self._apply_operation(principal, case_id, operation, "RECONCILED")

    def event(self, principal, case_id, command_id, event_id, kind, sequence, payload):
        self._role(principal, "backend")
        c = self.get(principal, case_id)
        if command_id != c["command_id"]:
            raise CaseError("UNBOUND_RESULT", "Event operation differs from case")
        op = self.backend.event(command_id, event_id, kind, sequence, payload)
        return self._apply_operation(principal, case_id, op, "ASYNC_EVENT")

    def human_result(self, principal, case_id, version, resolution, note):
        self._role(principal, "staff")
        with self.db.tx() as db:
            c = self._case(db, principal, case_id)
            self._version(c, version)
            if c["state"] != "HUMAN_REVIEW" or not c["handoff"] or not note.strip():
                raise CaseError("INVALID_STATE", "Open handoff and result note required")
            if resolution == "resume" and not c["command_id"]:
                c["state"] = "APPLICATION"
            elif resolution == "sync" and c["command_id"]:
                op = self.backend.lookup(c["command_id"])
                if op is None or op["state"] == "HUMAN_REVIEW":
                    raise CaseError("UNRESOLVED", "Business operation still requires investigation")
                c.update(operation=op, state=op["state"])
            elif resolution == "close_no_action" and not c["command_id"]:
                c["state"] = "CANCELLED"
            else:
                raise CaseError("UNRESOLVED", "Human text cannot manufacture a refund or completion")
            c["handoff"]["status"] = "RESOLVED"
            c["handoff"]["results"].append({"actor": principal.label(), "resolution": resolution, "note": clean(note)})
            self._save(db, c, principal, "HUMAN_RESULT", {"handoff": c["handoff"]})
        return c

    def cancel(self, principal, case_id, version):
        self._role(principal, "customer")
        with self.db.tx() as db:
            c = self._case(db, principal, case_id)
            self._version(c, version)
            if c["state"] not in EDITABLE:
                raise CaseError("ALREADY_SUBMITTED", "Submitted/unknown operations cannot be blindly cancelled; hand off")
            c.update(state="CANCELLED", plan=None)
            self._save(db, c, principal, "CANCELLED", {"business_write": False})
        return c

    def trace(self, principal, case_id):
        with self.db.tx() as db:
            self._case(db, principal, case_id)
            return [dict(sequence=seq, **json.loads(body)) for seq, body in db.execute("SELECT seq,body FROM journal WHERE case_id=? ORDER BY seq", (case_id,))]

    def attachment(self, principal, case_id, evidence_id):
        with self.db.tx() as db:
            self._case(db, principal, case_id)
            attachment = self.db.get(db, "attachment", evidence_id)
            if not attachment or attachment["case_id"] != case_id:
                raise CaseError("NOT_FOUND", "Evidence not found")
            return attachment

    def notifications(self, principal):
        self._role(principal, "customer")
        with self.db.tx() as db:
            return [n for n in self.db.all(db, "notice") if (n["tenant"], n["owner"]) == (principal.tenant, principal.account) and not n["read"]]

    def acknowledge(self, principal, notice_id):
        self._role(principal, "customer")
        with self.db.tx() as db:
            n = self.db.get(db, "notice", notice_id)
            if not n or (n["tenant"], n["owner"]) != (principal.tenant, principal.account):
                raise CaseError("NOT_FOUND", "Notification not found")
            n["read"] = True
            self.db.put(db, "notice", notice_id, n)
        return n

    def conversation_event(self, principal, session_id, role, content, detail=None):
        from contracts.request_ledger import SECRET_KEYS
        def sanitize(value):
            if isinstance(value, dict):
                return {k: "[REDACTED]" if re.sub(r"[^a-z0-9]", "", k.lower()) in SECRET_KEYS else sanitize(v) for k,v in value.items()}
            if isinstance(value, list):
                return [sanitize(v) for v in value]
            if isinstance(value, str):
                return re.sub(r"(?i)(?:sk-[a-z0-9_-]{8,}|Bearer\s+\S+)", "[REDACTED]", value)
            return value
        with self.db.tx() as db:
            s = self._session(db, principal, session_id)
            event = {"role": role, "content": clean(content), "detail": sanitize(detail), "timestamp": self.clock(),
                     "content_truncated": len(str(content)) > 6000}
            s["messages"].append(event)
            self.db.put(db, "session", session_id, s)
            for cid in s["cases"]:
                self.db.audit(db, cid, "CONVERSATION", principal.label(), event)
        return s


def status_text(case):
    labels = {"APPLICATION": "申请已登记，尚未执行", "NEEDS_INFORMATION": "等待补充信息",
              "NEEDS_EVIDENCE": "等待证据核验；图片尚未自动分析", "WAITING_CONFIRMATION": "请核对方案后确认，尚未提交业务申请",
              "SUBMITTING": "申请正在提交，结果尚未确认", "UNKNOWN": "执行结果未知，正在等待对账，禁止重复提交",
              "WAITING_RETURN": "换货或退货申请已受理，等待寄回；案件尚未完成", "RETURN_IN_TRANSIT": "寄回运输中",
              "INSPECTION_PENDING": "商家已收货，等待验收", "WAITING_REPLACEMENT": "等待补发或换货出库",
              "REPLACEMENT_IN_TRANSIT": "替换商品运输中，尚未完成", "REFUND_PROCESSING": "退款处理中，尚未确认到账",
              "COMPLETED": "案件已完成，已有业务结果证据", "HUMAN_REVIEW": "已转人工处理，尚未结案", "CANCELLED": "申请已关闭，未宣称已退款"}
    return labels[case["state"]]
