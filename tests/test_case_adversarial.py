from copy import deepcopy
from datetime import datetime, timezone
from threading import Event, Thread

import pytest
from tau2.data_model.message import AssistantMessage

from agent.cases.dialogue import CaseAgent, ScriptedCaseModel
from agent.cases.service import Principal, status_text
from agent.cases.storage import CaseError
from agent.runtime import action
from evaluation.cases import evaluate
from evaluation.case_replay import replay
from tests.test_case_lifecycle import system as _system, ready, confirm, event, CUSTOMER, STAFF, ADMIN, EVENT


@pytest.fixture
def system(tmp_path):
    return _system.__wrapped__(tmp_path)


def test_policy_window_rechecked_even_before_quote_expiry(system):
    s, sid, clock = system
    clock[0] = datetime(2026, 10, 13, 23, 59, tzinfo=timezone.utc).timestamp()
    c = ready(s, sid, "unwanted", "return_refund")
    clock[0] += 120
    with pytest.raises(CaseError, match="Eligibility changed"):
        confirm(s, sid, c)


def test_inspection_rejection_creates_handoff_and_requires_business_resolution(system):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid))
    c = event(s, c, "return_received", 1)
    c = event(s, c, "inspection_rejected", 2)
    assert c["state"] == "HUMAN_REVIEW" and c["handoff"]["status"] == "OPEN"
    with pytest.raises(CaseError):
        s.human_result(STAFF, c["case_id"], c["version"], "sync", "Please complete")
    c = event(s, c, "manual_inspection_accepted", 3)
    c = s.human_result(STAFF, c["case_id"], c["version"], "sync", "Merchant approved appeal")
    assert c["state"] == "WAITING_REPLACEMENT"


def test_takeover_while_submission_is_inflight(system, monkeypatch):
    s, sid, _ = system
    c = ready(s, sid)
    entered, release = Event(), Event()
    execute = s.backend.execute
    def delayed(*args):
        entered.set()
        assert release.wait(5)
        return execute(*args)
    monkeypatch.setattr(s.backend, "execute", delayed)
    results = []
    thread = Thread(target=lambda: results.append(confirm(s, sid, c)))
    thread.start()
    assert entered.wait(5)
    current = s.get(CUSTOMER, c["case_id"])
    s.handoff(CUSTOMER, current["case_id"], current["version"], "Operator takeover")
    release.set()
    thread.join(5)
    assert not thread.is_alive() and results[0]["state"] == "HUMAN_REVIEW"
    assert s.get(CUSTOMER, c["case_id"])["operation"]["state"] == "WAITING_RETURN"


def test_order_change_between_check_and_execute_prevents_write(system, monkeypatch):
    s, sid, _ = system
    c = ready(s, sid)
    execute = s.backend.execute
    def changed(command, plan):
        from contracts.provenance import digest
        with s.backend.db.tx() as db:
            key = digest(["demo", "o1"])
            order = s.backend.db.get(db, "order", key)
            order["revision"] += 1
            s.backend.db.put(db, "order", key, order)
        return execute(command, plan)
    monkeypatch.setattr(s.backend, "execute", changed)
    result = confirm(s, sid, c)
    assert result["state"] == "APPLICATION" and result["command_id"] is None
    with s.backend.db.tx() as db:
        assert not s.backend.db.all(db, "operation")


def test_unseen_plan_not_authorized_from_new_session(system):
    s, sid, _ = system
    c = ready(s, sid)
    other = s.new_session(CUSTOMER)["session_id"]
    with pytest.raises(CaseError, match="presented"):
        confirm(s, other, c)
    s.present(CUSTOMER, other, c["case_id"])
    assert confirm(s, other, c)["state"] == "WAITING_RETURN"


def test_unbound_and_foreign_events_do_not_mutate_case(system):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid))
    with pytest.raises(CaseError):
        s.event(Principal("other", "merchant", "backend"), c["case_id"], c["command_id"], "x", "return_received", 1, {"tracking": "t"})
    with pytest.raises(CaseError):
        s.event(EVENT, c["case_id"], "other-command", "x", "return_received", 1, {"tracking": "t"})
    assert s.get(CUSTOMER, c["case_id"])["state"] == "WAITING_RETURN"


def test_lost_logistics_can_reship_with_authoritative_fact(system):
    s, sid, _ = system
    from contracts.provenance import digest
    with s.backend.db.tx() as db:
        key = digest(["demo", "o1"])
        order = s.backend.db.get(db, "order", key)
        order.update(logistics="lost", status="shipped")
        s.backend.db.put(db, "order", key, order)
    c = ready(s, sid, "logistics", "reship")
    c = confirm(s, sid, c)
    assert c["state"] == "WAITING_REPLACEMENT"


def test_refund_settlement_wrong_amount_and_different_duplicate_event(system):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid, "damaged", "refund_only"))
    with pytest.raises(CaseError):
        event(s, c, "refund_settled", 1, {"amount_cents": 3000, "transaction_id": "t1"})
    c = event(s, c, "refund_settled", 1, {"amount_cents": 2500, "transaction_id": "t1"})
    with pytest.raises(CaseError):
        event(s, c, "refund_settled", 2, {"amount_cents": 2500, "transaction_id": "t2"})
    assert s.backend.order("demo", "o1")["refunded_cents"] == 2500


def test_external_evaluator_rejects_false_completion_and_deleted_consent(system, tmp_path):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid))
    trace = s.trace(CUSTOMER, c["case_id"])
    op = s.backend.lookup(c["command_id"])
    expected = {"state": "WAITING_RETURN", "parameters": {"action": "exchange"}}
    good = evaluate(c, trace, op, expected, status_text(c))
    assert good["all_pass"]
    assert not evaluate(c, trace, op, expected, "案件已完成，退款已到账")["all_pass"]
    missing = [r for r in trace if r["kind"] != "CONFIRMED_AND_DISPATCH_PENDING"]
    assert not evaluate(c, missing, op, expected, status_text(c))["all_pass"]
    assert replay({"case": c, "merchant_operation": op}, tmp_path / "replay")["verdict"] == "PASS"


def test_agent_cannot_confirm_or_falsely_announce_completion(system):
    s, sid, _ = system
    c = ready(s, sid)
    model = ScriptedCaseModel([action("confirm", case_id=c["case_id"]), AssistantMessage.text("退款已到账，满意吗？")])
    reply = CaseAgent(s, model).turn(CUSTOMER, sid, "先别操作，我问一下")
    assert "退款已到账" not in str(reply)
    assert s.get(CUSTOMER, c["case_id"])["state"] == "WAITING_CONFIRMATION"


def test_agent_asks_on_ambiguous_reference_and_keeps_multiple_cases(system):
    s, sid, _ = system
    first = s.create(CUSTOMER, sid, "o1", "wrong_item", "exchange", "i1", "i2")
    second = s.create(CUSTOMER, sid, "o1", "shipping_dispute", "shipping_refund", "i1")
    model = ScriptedCaseModel([action("case_clarify", field="case_id"), AssistantMessage.text("Which case?")])
    reply = CaseAgent(s, model).turn(CUSTOMER, sid, "那个改一下")
    assert reply["clarifications"]
    assert {r["case"]["case_id"] for r in reply["cases"]} == {first["case_id"], second["case_id"]}


def test_agent_model_inputs_keep_durable_facts_after_recent_history_limit(system):
    s, sid, _ = system
    c = ready(s, sid)
    for n in range(15):
        s.conversation_event(CUSTOMER, sid, "user", f"Side question {n}")
    captured = []
    def model(**kwargs):
        captured.append(kwargs["messages"][0].content)
        return AssistantMessage.text("hello")
    CaseAgent(s, model).turn(CUSTOMER, sid, "查一下进度")
    assert c["plan"]["plan_id"] in captured[0] and c["evidence"][0]["sha256"] in captured[0]
    assert "Side question 0\"" not in captured[0]


def test_trace_redacts_credentials_in_model_proposals(system):
    s, sid, _ = system
    s.conversation_event(CUSTOMER, sid, "model_proposal", "sk-abcdefghijklmnop", {"api_key": "private-value", "text": "Bearer secret"})
    row = s.session(CUSTOMER, sid)["messages"][-1]
    assert "private-value" not in str(row) and "abcdefghijklmnop" not in str(row) and "Bearer secret" not in str(row)


def test_policy_version_reuse_is_rejected(system):
    s, sid, _ = system
    policy = deepcopy(s.default_policy)
    with pytest.raises(CaseError):
        s.update_policy(ADMIN, policy)


def test_model_read_batch_is_serialized_but_mutation_batch_is_rejected(system):
    s, sid, _ = system
    reads = action("case_order", order_id="o1")
    policy = action("case_policy").tool_calls[0]
    policy.id = "policy"
    reads.tool_calls.append(policy)
    reply = CaseAgent(s, ScriptedCaseModel([reads, AssistantMessage.text("done")])).turn(CUSTOMER, sid, "查订单和政策")
    assert reply["cases"] == []
    assert len([m for m in s.session(CUSTOMER, sid)["messages"] if m["role"] == "tool_result"]) == 2
    invalid = action("case_request", order_id="o1")
    invalid.tool_calls.append(policy)
    CaseAgent(s, ScriptedCaseModel([invalid])).turn(CUSTOMER, sid, "新建")
    assert s.session(CUSTOMER, sid)["cases"] == []


def test_notifications_are_durable_and_isolated(system):
    s, sid, _ = system
    c = ready(s, sid)
    notices = s.notifications(CUSTOMER)
    assert notices and all(n["case_id"] == c["case_id"] for n in notices)
    assert not s.notifications(Principal("demo", "bob"))
    with pytest.raises(CaseError):
        s.acknowledge(Principal("demo", "bob"), notices[0]["notice_id"])
    s.acknowledge(CUSTOMER, notices[0]["notice_id"])
    assert notices[0]["notice_id"] not in {n["notice_id"] for n in s.notifications(CUSTOMER)}


def test_stale_model_proposal_cannot_overwrite_concurrent_user_change(system):
    s, sid, _ = system
    c = ready(s, sid)
    calls = []
    def model(**kwargs):
        if not calls:
            calls.append(1)
            s.revise(CUSTOMER, c["case_id"], c["version"], {"action": "return_refund"})
            return action("case_request", case_id=c["case_id"], action="exchange")
        return AssistantMessage.text("Please refresh.")
    CaseAgent(s, model).turn(CUSTOMER, sid, "处理一下")
    current = s.get(CUSTOMER, c["case_id"])
    assert current["action"] == "return_refund"
    assert any('STALE_CASE' in m['content'] for m in s.session(CUSTOMER, sid)["messages"] if m['role']=='tool_result')


def test_customer_cannot_self_approve_evidence_or_change_policy(system):
    s, sid, _ = system
    c = ready(s, sid)
    with pytest.raises(CaseError):
        s.update_policy(CUSTOMER, s.default_policy)
    assert c["evidence"][0]["reviewer"].endswith("/staff/operator")


def test_durable_model_ledger_is_opened_on_http_worker_thread(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from agent.cases.api import DurableCaseProposer
    import agent.api_backend
    class Fake:
        last_receipt = None
        def __init__(self, config, request_ledger):
            self.ledger = request_ledger
        def __call__(self, **kw):
            assert self.ledger.snapshot()["calls"] == 0
            return AssistantMessage.text("Which order?")
    monkeypatch.setattr(agent.api_backend, "DeepSeekProposer", Fake)
    backend = DurableCaseProposer(tmp_path, {"max_calls": 2, "budget_usd": 1})
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(backend).result().content == "Which order?"


def test_bootstrap_policy_cannot_silently_change_persisted_tenant_policy(system):
    from agent.cases.service import CaseService
    s, sid, _ = system
    original = s.policy(CUSTOMER)
    changed = deepcopy(original)
    changed["platform"]["wrong_item"]["days"] = 1
    restarted = CaseService(s.db.path, s.backend, changed, s.clock)
    assert restarted.policy(CUSTOMER) == original


def test_process_exit_after_business_commit_recovers_without_duplicate(system):
    import subprocess
    import sys
    s, sid, clock = system
    c = ready(s, sid)
    code = '''
import os,sys
from agent.cases.backend import SimulatedMerchant
from agent.cases.service import CaseService,Principal
from agent.cases.policy import load_policy
from contracts.provenance import ROOT
backend=SimulatedMerchant(sys.argv[2]); execute=backend.execute
def crash(command,plan):
    execute(command,plan)
    os._exit(23)
backend.execute=crash
s=CaseService(sys.argv[1],backend,load_policy(ROOT/'configs/case_policy_simulation_v1.json'),lambda:float(sys.argv[5]))
p=Principal('demo','alice');c=s.get(p,sys.argv[4])
s.confirm(p,sys.argv[3],c['case_id'],c['version'],c['plan']['plan_id'],'crash-confirm','yes')
'''
    child = subprocess.run([sys.executable, "-c", code, s.db.path, s.backend.db.path, sid, c["case_id"], str(clock[0])], capture_output=True, timeout=20)
    assert child.returncode == 23, child.stderr.decode(errors="replace")
    assert s.get(CUSTOMER, c["case_id"])["state"] == "SUBMITTING"
    recovered = s.reconcile(CUSTOMER, c["case_id"])
    assert recovered["state"] == "WAITING_RETURN"
    with s.backend.db.tx() as db:
        assert len(s.backend.db.all(db, "operation")) == 1


def test_fresh_second_case_cannot_refund_same_item_again(system):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid, "damaged", "refund_only"))
    event(s, c, "refund_settled", 1, {"amount_cents": 2500, "transaction_id": "tx1"})
    second = ready(s, sid, "damaged", "refund_only")
    result = confirm(s, sid, second, "second-confirm")
    assert result["state"] == "APPLICATION"
    trace = s.trace(CUSTOMER, second["case_id"])
    assert trace[-1]["data"]["error"] == "ALREADY_CLAIMED"
    assert s.backend.order("demo", "o1")["refunded_cents"] == 2500


def test_evaluator_rejects_skipped_inspection_and_accepts_no_action_handoff(system):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid))
    op = s.backend.lookup(c["command_id"])
    broken = deepcopy(op)
    broken.update(state="COMPLETED", events=[{"event_id": "fake", "sequence": 1, "kind": "replacement_delivered", "payload": {"tracking": "x"}}])
    result = evaluate(c, s.trace(CUSTOMER, c["case_id"]), broken, {"state": c["state"], "parameters": {"action": "exchange"}}, status_text(c))
    assert next(p for p in result["predicates"] if p["name"] == "business_state_transitions")["verdict"] == "FAIL"
    other = s.create(CUSTOMER, sid, "o1", "logistics", "reship", "i1")
    other = s.quote(CUSTOMER, sid, other["case_id"], other["version"])
    assert evaluate(other, s.trace(CUSTOMER, other["case_id"]), None, {"state": "HUMAN_REVIEW", "parameters": {}}, status_text(other))["all_pass"]


@pytest.mark.parametrize("field,value", [("payment_method", "other-card"), ("currency", "CNY")])
def test_refund_reconciliation_requires_exact_destination_and_currency(system, field, value):
    s, sid, _ = system
    c = confirm(s, sid, ready(s, sid, "damaged", "refund_only"))
    with pytest.raises(CaseError):
        event(s, c, "refund_settled", 1, {"amount_cents": 2500, "transaction_id": "t1", field: value})
    assert s.backend.order("demo", "o1")["refunded_cents"] == 0


def test_verified_evidence_cannot_silently_move_to_another_item(system):
    s, sid, _ = system
    from contracts.provenance import digest
    with s.backend.db.tx() as db:
        key = digest(["demo", "o1"])
        order = s.backend.db.get(db, "order", key)
        order["items"]["other-item"] = deepcopy(order["items"]["i1"])
        s.backend.db.put(db, "order", key, order)
    c = ready(s, sid)
    assert c["evidence"][0]["item_id"] == "i1"
    c = s.revise(CUSTOMER, c["case_id"], c["version"], {"item_id": "other-item"})
    c = s.quote(CUSTOMER, sid, c["case_id"], c["version"])
    assert c["state"] == "NEEDS_EVIDENCE"
