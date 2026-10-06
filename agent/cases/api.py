"""Authenticated local HTTP surface for the simulated persistent case system."""
import json
import os
from pathlib import Path
import secrets
import threading

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from agent.cases.backend import SimulatedMerchant
from agent.cases.policy import load_policy
from agent.cases.service import CaseService, Principal, status_text
from agent.cases.storage import CaseError
from contracts.provenance import ROOT


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Create(Body):
    order_id: str = Field(min_length=1, max_length=100)
    issue: str | None = None
    action: str | None = None
    item_id: str | None = None
    target_item: str | None = None


class Version(Body):
    version: int = Field(ge=1)


class Revision(Version):
    changes: dict[str, str]


class Confirmation(Version):
    plan_id: str
    request_id: str = Field(min_length=1, max_length=128)
    text: str = Field(max_length=100)


class Evidence(Version):
    mime: str
    content_b64: str = Field(max_length=1400000)
    note: str = Field(default="", max_length=2000)


class Review(Version):
    evidence_id: str
    verified: bool
    reason: str = Field(min_length=1, max_length=2000)


class Event(Body):
    command_id: str
    event_id: str = Field(min_length=1, max_length=128)
    kind: str
    sequence: int = Field(ge=1)
    payload: dict


class Handoff(Version):
    reason: str = Field(min_length=1, max_length=2000)


class HumanResult(Version):
    resolution: str
    note: str = Field(min_length=1, max_length=2000)


class Message(Body):
    text: str = Field(min_length=1, max_length=4000)


class DurableCaseProposer:
    """Open the existing durable ledger on the actual request thread, never share a SQLite connection."""
    def __init__(self, directory, config):
        self.config = config
        self.path = directory / "model_requests.sqlite3"
        self.last_receipt = None
        ledger = self._ledger(create=not self.path.exists())
        ledger.close()

    def _ledger(self, create=False):
        from contracts.request_ledger import RequestLedger
        return RequestLedger(self.path, binding={"config": self.config, "purpose": "case_service"},
                             initial_budget={"calls": 0, "conservative_cost_usd": 0.0, "billing_unknown": False},
                             max_calls=self.config["max_calls"], budget_usd=self.config["budget_usd"], create=create)

    def __call__(self, **kwargs):
        from agent.api_backend import DeepSeekProposer
        self.last_receipt = None
        ledger, backend = self._ledger(), None
        try:
            backend = DeepSeekProposer(self.config, request_ledger=ledger)
            return backend(**kwargs)
        finally:
            if backend is not None:
                self.last_receipt = backend.last_receipt
            ledger.close()


def create_app(service, credentials, proposer=None, model="not-configured"):
    if not credentials or any(not t or p.role not in {"customer", "staff", "backend", "admin"} for t, p in credentials.items()):
        raise ValueError("Explicit server-side credentials and roles are required")
    app = FastAPI(title="Simulated Aftersales Case Service", version="0.1.0")
    model_lock = threading.Lock()

    def auth(authorization: str = Header(default="")):
        if not authorization.startswith("Bearer "):
            raise HTTPException(401, "Authentication required")
        supplied = authorization[7:]
        for token, principal in credentials.items():
            if secrets.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
                return principal
        raise HTTPException(401, "Invalid credential")

    def envelope(case):
        return {"case": case, "message": status_text(case), "backend": "AUTHOR_DEFINED_SIMULATION", "vision_enabled": False}

    @app.exception_handler(CaseError)
    async def case_error(request, exc):
        status = 404 if exc.code == "NOT_FOUND" else 403 if exc.code == "FORBIDDEN" else 409
        return JSONResponse(status_code=status, content={"code": exc.code, "detail": exc.detail})

    @app.get("/health")
    def health():
        return {"mode": "SIMULATION", "vision_enabled": False, "model_configured": proposer is not None}

    @app.post("/sessions")
    def session(p=Depends(auth)):
        return service.new_session(p)

    @app.get("/notifications")
    def notifications(p=Depends(auth)):
        return service.notifications(p)

    @app.post("/notifications/{notice_id}/ack")
    def acknowledge(notice_id: str, p=Depends(auth)):
        return service.acknowledge(p, notice_id)

    @app.get("/sessions/{sid}")
    def read_session(sid: str, p=Depends(auth)):
        return service.session(p, sid)

    @app.get("/orders/{order_id}")
    def order(order_id: str, p=Depends(auth)):
        return service.order(p, order_id)

    @app.get("/policies")
    def policy(p=Depends(auth)):
        return service.policy(p)

    @app.put("/policies")
    def update_policy(body: dict, p=Depends(auth)):
        return service.update_policy(p, body)

    @app.post("/sessions/{sid}/cases")
    def create(sid: str, body: Create, p=Depends(auth)):
        return envelope(service.create(p, sid, **body.model_dump()))

    @app.get("/cases/{cid}")
    def get(cid: str, p=Depends(auth)):
        return envelope(service.get(p, cid))

    @app.post("/sessions/{sid}/cases/{cid}/present")
    def present(sid: str, cid: str, p=Depends(auth)):
        return envelope(service.present(p, sid, cid))

    @app.patch("/cases/{cid}")
    def revise(cid: str, body: Revision, p=Depends(auth)):
        return envelope(service.revise(p, cid, body.version, body.changes))

    @app.post("/sessions/{sid}/cases/{cid}/quote")
    def quote(sid: str, cid: str, body: Version, p=Depends(auth)):
        return envelope(service.quote(p, sid, cid, body.version))

    @app.post("/sessions/{sid}/cases/{cid}/confirm")
    def confirm(sid: str, cid: str, body: Confirmation, p=Depends(auth)):
        return envelope(service.confirm(p, sid, cid, body.version, body.plan_id, body.request_id, body.text))

    @app.post("/cases/{cid}/evidence")
    def evidence(cid: str, body: Evidence, p=Depends(auth)):
        return envelope(service.evidence(p, cid, body.version, body.mime, body.content_b64, body.note))

    @app.get("/cases/{cid}/evidence/{eid}")
    def attachment(cid: str, eid: str, p=Depends(auth)):
        return service.attachment(p, cid, eid)

    @app.post("/cases/{cid}/evidence-review")
    def review(cid: str, body: Review, p=Depends(auth)):
        return envelope(service.review_evidence(p, cid, **body.model_dump()))

    @app.post("/cases/{cid}/events")
    def event(cid: str, body: Event, p=Depends(auth)):
        return envelope(service.event(p, cid, **body.model_dump()))

    @app.post("/cases/{cid}/reconcile")
    def reconcile(cid: str, p=Depends(auth)):
        return envelope(service.reconcile(p, cid))

    @app.post("/cases/{cid}/handoff")
    def handoff(cid: str, body: Handoff, p=Depends(auth)):
        return envelope(service.handoff(p, cid, body.version, body.reason))

    @app.post("/cases/{cid}/human-result")
    def human_result(cid: str, body: HumanResult, p=Depends(auth)):
        return envelope(service.human_result(p, cid, **body.model_dump()))

    @app.post("/cases/{cid}/cancel")
    def cancel(cid: str, body: Version, p=Depends(auth)):
        return envelope(service.cancel(p, cid, body.version))

    @app.get("/cases/{cid}/trace")
    def trace(cid: str, p=Depends(auth)):
        return service.trace(p, cid)

    @app.post("/sessions/{sid}/messages")
    def message(sid: str, body: Message, p=Depends(auth)):
        service.session(p, sid)
        if proposer is None:
            raise HTTPException(503, "No model configured; typed case API remains available")
        from agent.cases.dialogue import CaseAgent
        with model_lock:
            return CaseAgent(service, proposer, model).turn(p, sid, body.text)

    return app


def app_from_env():
    directory = Path(os.environ["CASE_SERVICE_DATA"])
    credentials = {k: Principal(**v) for k, v in json.loads(os.environ["CASE_SERVICE_AUTH_JSON"]).items()}
    service = CaseService(directory / "cases.sqlite3", SimulatedMerchant(directory / "merchant.sqlite3"),
                          load_policy(ROOT / "configs/case_policy_simulation_v1.json"))
    proposer, model = None, "not-configured"
    if os.environ.get("CASE_MODEL_CONFIG"):
        config = json.loads(Path(os.environ["CASE_MODEL_CONFIG"]).read_text(encoding="utf-8"))
        proposer, model = DurableCaseProposer(directory, config), config["model"]
    return create_app(service, credentials, proposer, model)
