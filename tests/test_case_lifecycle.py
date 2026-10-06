import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from agent.cases.api import create_app
from agent.cases.backend import SimulatedMerchant
from agent.cases.policy import load_policy
from agent.cases.service import CaseService, Principal, status_text
from agent.cases.storage import CaseError
from contracts.provenance import ROOT


CUSTOMER = Principal("demo", "alice")
STAFF = Principal("demo", "operator", "staff")
ADMIN = Principal("demo", "admin", "admin")
EVENT = Principal("demo", "merchant", "backend")
IMAGE = base64.b64encode(b"\x89PNG\r\n\x1a\nSIMULATED_ATTACHMENT_NOT_VISUAL_ANALYSIS").decode()


@pytest.fixture
def system(tmp_path):
    backend = SimulatedMerchant(tmp_path / "merchant.sqlite3")
    backend.seed({"tenant": "demo", "owner": "alice", "order_id": "o1", "status": "delivered",
                  "delivered_on": "2026-10-06", "ordered_on": "2026-10-06", "logistics": "delivered", "shipping_cents": 800,
                  "payment_method": "original", "currency": "USD", "items": {"i1": {"product_id": "p1", "price_cents": 2500}},
                  "variants": {"i2": {"product_id": "p1", "price_cents": 2500, "available": True}}})
    clock = [datetime(2026, 10, 6, tzinfo=timezone.utc).timestamp()]
    service = CaseService(tmp_path / "cases.sqlite3", backend, load_policy(ROOT / "configs/case_policy_simulation_v1.json"), lambda: clock[0])
    return service, service.new_session(CUSTOMER)["session_id"], clock


def ready(service, sid, issue="wrong_item", action="exchange"):
    c = service.create(CUSTOMER, sid, "o1", issue, action, "i1", "i2" if action == "exchange" else None)
    c = service.evidence(CUSTOMER, c["case_id"], c["version"], "image/png", IMAGE, "User-supplied evidence")
    c = service.review_evidence(STAFF, c["case_id"], c["version"], c["evidence"][0]["evidence_id"], True, "Simulated staff verification")
    return service.quote(CUSTOMER, sid, c["case_id"], c["version"])


def confirm(s, sid, c, key="confirm-1"):
    return s.confirm(CUSTOMER, sid, c["case_id"], c["version"], c["plan"]["plan_id"], key, "确认")


def event(s, c, kind, sequence, payload=None, event_id=None):
    if kind == "refund_settled" and payload is not None:
        payload = {"payment_method": "original", "currency": "USD", **payload}
    return s.event(EVENT, c["case_id"], c["command_id"], event_id or f"event-{sequence}", kind, sequence,
                   payload or {"tracking": "parcel1", "inspection_reference": "inspection1"})


def test_exchange_survives_new_service_and_cross_session(system):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid))
    assert c["state"] == "WAITING_RETURN" and "尚未完成" in status_text(c)
    fresh = CaseService(s.db.path, SimulatedMerchant(s.backend.db.path), s.default_policy, s.clock)
    sid2 = fresh.new_session(CUSTOMER)["session_id"]
    assert fresh.present(CUSTOMER, sid2, c["case_id"])["state"] == "WAITING_RETURN"
    for seq, kind in enumerate(["return_shipped", "return_received", "inspection_accepted", "replacement_shipped", "replacement_delivered"], 1):
        c = event(fresh, c, kind, seq)
    assert c["state"] == "COMPLETED"
    assert fresh.backend.order("demo", "o1")["refunded_cents"] == 0


@pytest.mark.parametrize("fault,expected", [("timeout_before", "UNKNOWN"), ("timeout_after", "WAITING_RETURN")])
def test_timeout_never_resends_and_reconciles(system, fault, expected):
    s, sid, _ = system
    plan = ready(s, sid)
    s.backend.next_fault = fault
    c = confirm(s, sid, plan)
    assert c["state"] == "UNKNOWN"
    assert confirm(s, sid, plan)["state"] == "UNKNOWN"
    c = s.reconcile(CUSTOMER, c["case_id"])
    assert c["state"] == expected
    with pytest.raises(CaseError):
        s.cancel(CUSTOMER, c["case_id"], c["version"])


def test_duplicate_events_and_changed_content(system):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid))
    c = event(s, c, "return_received", 1)
    version = c["version"]
    assert event(s, c, "return_received", 1)["version"] == version
    with pytest.raises(CaseError, match="reused"):
        event(s, c, "return_received", 1, {"tracking": "other"})


def test_out_of_order_and_false_completion_rejected(system):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid))
    for kind, seq in [("replacement_delivered", 1), ("return_received", 2), ("refund_settled", 1)]:
        with pytest.raises(CaseError):
            event(s, c, kind, seq)
    assert s.get(CUSTOMER, c["case_id"])["state"] == "WAITING_RETURN"


def test_changed_goal_invalidates_old_consent(system):
    s, sid, _ = system
    old = ready(s, sid)
    new = s.revise(CUSTOMER, old["case_id"], old["version"], {"action": "return_refund"})
    with pytest.raises(CaseError):
        confirm(s, sid, old)
    new = s.quote(CUSTOMER, sid, new["case_id"], new["version"])
    assert new["plan"]["action"] == "return_refund"
    assert confirm(s, sid, new)["state"] == "WAITING_RETURN"


def test_policy_conflict_and_policy_update(system):
    s, sid, _ = system
    c = ready(s, sid)
    policy = deepcopy(s.default_policy)
    policy["version"] = "v2"
    policy["shop"]["wrong_item"] = {"actions": ["return_refund"], "days": 7, "evidence": True}
    s.update_policy(ADMIN, policy)
    with pytest.raises(CaseError, match="policy changed"):
        confirm(s, sid, c)
    c = s.quote(CUSTOMER, sid, c["case_id"], c["version"])
    assert c["state"] == "HUMAN_REVIEW" and c["handoff"]["reason"] == "POLICY_CONFLICT"


def test_expired_plan(system):
    s, sid, clock = system
    c = ready(s, sid)
    clock[0] += 901
    with pytest.raises(CaseError, match="expired"):
        confirm(s, sid, c)


def test_concurrent_duplicate_confirm_only_one_operation(system):
    s, sid, _ = system
    c = ready(s, sid)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda _: confirm(s, sid, c), range(2)))
    assert rows[0]["command_id"] == rows[1]["command_id"]
    with s.backend.db.tx() as db:
        assert len(s.backend.db.all(db, "operation")) == 1


def test_cross_case_double_refund_and_duplicate_settlement(system):
    s, sid, _ = system
    first = ready(s, sid, "damaged", "refund_only")
    second = ready(s, sid, "damaged", "refund_only")
    s.present(CUSTOMER, sid, first["case_id"])
    c = confirm(s, sid, first)
    with pytest.raises(CaseError):
        confirm(s, sid, second, "second")
    c = event(s, c, "refund_settled", 1, {"amount_cents": 2500, "transaction_id": "refund1"})
    assert c["state"] == "COMPLETED"
    event(s, c, "refund_settled", 1, {"amount_cents": 2500, "transaction_id": "refund1"})
    assert s.backend.order("demo", "o1")["refunded_cents"] == 2500


def test_human_takeover_does_not_lose_inflight_operation(system):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid))
    c = s.handoff(CUSTOMER, c["case_id"], c["version"], "Need operator assistance")
    assert c["handoff"]["operation"]["state"] == "WAITING_RETURN"
    for seq,kind in enumerate(["return_received", "inspection_accepted", "replacement_shipped", "replacement_delivered"], 1):
        c = event(s, c, kind, seq)
    assert c["state"] == "HUMAN_REVIEW" and c["operation"]["state"] == "COMPLETED"
    c = s.human_result(STAFF, c["case_id"], c["version"], "sync", "Verified merchant operation")
    assert c["state"] == "COMPLETED"


def test_staff_cannot_manufacture_completion(system):
    s, sid, _ = system
    c = ready(s, sid)
    c = s.handoff(CUSTOMER, c["case_id"], c["version"], "Please help")
    with pytest.raises(CaseError):
        s.human_result(STAFF, c["case_id"], c["version"], "completed", "Refund done")


def test_evidence_upload_is_not_image_understanding(system):
    s, sid, _ = system
    c = s.create(CUSTOMER, sid, "o1", "wrong_item", "exchange", "i1", "i2")
    c = s.evidence(CUSTOMER, c["case_id"], c["version"], "image/png", IMAGE, "wrong shipment")
    assert c["evidence"][0]["vision_analyzed"] is False
    c = s.quote(CUSTOMER, sid, c["case_id"], c["version"])
    assert c["state"] == "NEEDS_EVIDENCE"
    with pytest.raises(CaseError):
        s.review_evidence(CUSTOMER, c["case_id"], c["version"], c["evidence"][0]["evidence_id"], True, "Self approve")


def test_api_identity_event_and_attachment_isolation(system):
    s, sid, _ = system
    c = ready(s, sid)
    app = create_app(s, {"alice-token": CUSTOMER, "bob-token": Principal("demo", "bob"),
                         "other-tenant": Principal("other", "alice"), "staff-token": STAFF})
    client = TestClient(app)
    assert client.get('/cases/' + c["case_id"]).status_code == 401
    for token in ["bob-token", "other-tenant"]:
        headers = {"Authorization": "Bearer " + token}
        for path in [f'/cases/{c["case_id"]}', f'/sessions/{sid}', f'/cases/{c["case_id"]}/trace',
                     f'/cases/{c["case_id"]}/evidence/{c["evidence"][0]["evidence_id"]}']:
            assert client.get(path, headers=headers).status_code == 404
    event_body = {"command_id": "fake", "event_id": "e1", "kind": "refund_settled", "sequence": 1, "payload": {}}
    assert client.post(f'/cases/{c["case_id"]}/events', json=event_body, headers={"Authorization": "Bearer alice-token"}).status_code == 403


@pytest.mark.parametrize("issue,action", [("unwanted", "return_refund"), ("damaged", "refund_only"),
                                          ("missing_item", "reship"), ("shipping_dispute", "shipping_refund")])
def test_other_remedies_reach_distinct_business_completion(system, issue, action):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid, issue, action))
    seq = 0
    if action == "return_refund":
        for kind in ["return_received", "inspection_accepted"]:
            seq += 1
            c = event(s, c, kind, seq)
    if action == "reship":
        c = event(s, c, "replacement_shipped", 1)
        c = event(s, c, "replacement_delivered", 2)
    else:
        assert c["state"] == "REFUND_PROCESSING"
        c = event(s, c, "refund_settled", seq + 1, {"amount_cents": c["operation"]["plan"]["amount_cents"], "transaction_id": "tx1"})
    assert c["state"] == "COMPLETED"


def test_nonlost_logistics_requires_human_investigation(system):
    s, sid, _ = system
    c = ready(s, sid, "logistics", "reship")
    assert c["state"] == "HUMAN_REVIEW"
