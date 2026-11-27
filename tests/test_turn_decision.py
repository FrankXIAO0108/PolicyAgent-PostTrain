"""Shadow finish facts describe flow, never task success or permissions."""
from dataclasses import FrozenInstanceError, asdict

import pytest

from agent.turn_decision import TurnFacts, finish_turn


@pytest.mark.parametrize("facts,action,reason", [
    (TurnFacts(), "WAIT_USER", "INSUFFICIENT_FLOW_EVIDENCE"),
    (TurnFacts(reply_kind="TEXT"), "WAIT_USER", "TEXT_RESPONSE_NOT_TASK_VERIFICATION"),
    (TurnFacts(reply_kind="EMPTY"), "WAIT_USER", "EMPTY_RESPONSE_NO_AUTOMATIC_RETRY"),
    (TurnFacts(pending_confirmation=True), "WAIT_USER", "AWAITING_CONFIRMATION"),
    (TurnFacts(reply_kind="TOOL"), "CONTINUE_TOOLS", "TOOL_RESULT_PENDING"),
    (TurnFacts(pending_calls=1), "CONTINUE_TOOLS", "TOOL_RESULT_PENDING"),
    (TurnFacts(unknown_writes=1), "RECONCILE", "UNKNOWN_WRITE_REQUIRES_RECONCILIATION"),
    (TurnFacts(locked_orders=1, pending_calls=1, handoff_requested=True), "RECONCILE", "UNKNOWN_WRITE_REQUIRES_RECONCILIATION"),
    (TurnFacts(pending_calls=1, handoff_requested=True), "CONTINUE_TOOLS", "TOOL_RESULT_PENDING"),
    (TurnFacts(handoff_requested=True, pending_confirmation=True), "HANDOFF", "HANDOFF_REQUESTED_NOT_TASK_SUCCESS"),
    (TurnFacts(operation_status="SUCCEEDED", reply_kind="TEXT"), "WAIT_USER", "OPERATION_VERIFIED_NOT_TASK_SUCCESS"),
])
def test_only_observed_flow_is_described(facts, action, reason):
    before = asdict(facts)
    result = finish_turn(facts)
    assert result["action"] == action and result["reason"] == reason
    assert result["schema_version"] == "shadow-turn-v1"
    assert result["mode"] == "SHADOW"
    assert result["task_success"] == result["case_complete"] == "NOT_EVALUATED"
    assert result["unresolved_requests"] == "UNKNOWN"
    assert result["facts"] == before == asdict(facts)
    assert "authorized" not in result


@pytest.mark.parametrize("stop,action,reason", [
    ("SESSION_PAUSED", "PAUSE", "SESSION_PAUSED"),
    ("USER_STOP", "STOP", "USER_STOP"),
    ("USER_INTERRUPTED", "STOP", "USER_INTERRUPTED"),
    ("STEP_BUDGET", "STOP", "BUDGET_EXHAUSTED"),
    ("REPEATED_READ_LIMIT", "STOP", "BUDGET_EXHAUSTED"),
    ("USER_TURN_BUDGET", "STOP", "BUDGET_EXHAUSTED"),
    ("EMPTY_MODEL_TURN_LIMIT", "STOP", "MODEL_ENDED_WITHOUT_TASK_VERIFICATION"),
    ("MODEL_EOS_BEFORE_USER_STOP", "STOP", "MODEL_ENDED_WITHOUT_TASK_VERIFICATION"),
    ("RUNTIME_ERROR:TimeoutError", "STOP", "RUNTIME_ERROR_UNCLASSIFIED"),
    ("AGENT_ERROR", "STOP", "RUNTIME_ERROR_UNCLASSIFIED"),
    ("FINISH", "STOP", "DRIVER_ENDED_NOT_EVALUATED"),
    ("UNRECOGNIZED_DRIVER_TAG", "STOP", "DRIVER_ENDED_NOT_EVALUATED"),
])
def test_stop_never_erases_unresolved_state_or_infers_success(stop, action, reason):
    facts = TurnFacts(unknown_writes=1, locked_orders=1, pending_confirmation=True, handoff_requested=True)
    result = finish_turn(facts, driver_stop_reason=stop)
    assert (result["action"], result["reason"]) == (action, reason)
    assert result["facts"] == asdict(facts)
    assert result["driver_stop_reason"] == stop
    assert result["task_success"] == result["case_complete"] == "NOT_EVALUATED"


def test_runtime_reason_has_priority_but_driver_evidence_remains():
    result = finish_turn(TurnFacts(), runtime_stop_reason="STEP_BUDGET", driver_stop_reason="SESSION_PAUSED")
    assert result["action"] == "STOP" and result["reason"] == "BUDGET_EXHAUSTED"
    assert result["runtime_stop_reason"] == "STEP_BUDGET"
    assert result["driver_stop_reason"] == "SESSION_PAUSED"


@pytest.mark.parametrize("bad", [
    {"reply_kind": "SUCCESS"}, {"guard_mode": "ENABLED"},
    {"pending_calls": -1}, {"pending_calls": True}, {"unknown_writes": "0"},
    {"locked_orders": 0.5}, {"pending_confirmation": 1}, {"handoff_requested": "yes"},
])
def test_invalid_fact_types_do_not_become_plausible_state(bad):
    with pytest.raises(ValueError):
        TurnFacts(**bad)


def test_whitelist_rejects_hidden_task_and_mutation():
    with pytest.raises(TypeError):
        TurnFacts(hidden_goal="PRIVATE_CANARY")
    with pytest.raises(TypeError):
        finish_turn({"task": "PRIVATE_CANARY"})
    with pytest.raises(TypeError):
        finish_turn(TurnFacts(), driver_stop_reason={"goal": "PRIVATE_CANARY"})
    facts = TurnFacts(guard_mode="OFF")
    with pytest.raises(FrozenInstanceError):
        facts.guard_mode = "ENFORCE"
    assert finish_turn(facts)["facts"]["pending_confirmation"] is None
