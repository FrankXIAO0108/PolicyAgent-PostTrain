"""Opt-in shadow flow does not change real local tools or training targets.

Model/user inputs are scripted. CharacterTokenizer below is a synthetic oracle,
not a claim about Qwen tokenization or learned model quality.
"""
from copy import deepcopy
from datetime import datetime
import json

import pytest
from tau2.data_model.message import AssistantMessage as A, UserMessage as U

from agent.cli import _interactive_loop
from agent.dialogue import run_dialogue
from agent.runtime import Session, ScriptedProposer, action, extension_environment
from posttrain.decisions import export_decisions
from src.training.run_teacher_sft import build_chat, tokenize_row
from tests.test_token_audit import CharacterTokenizer


RETURN = "return_delivered_order_items"
ARGS = {"order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"}


@pytest.fixture(autouse=True)
def fixed_message_time(monkeypatch):
    import tau2.utils.utils as utils

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 8, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(utils, "datetime", FixedDateTime)


def new_session(enabled, *, baseline=False, max_steps=60, reliable=False, backend=None):
    backend = backend or ScriptedProposer()
    session = Session(extension_environment(), task_id="extension:SIMULATED-shadow-flow",
                      model="scripted-shadow-fixture", proposer=backend, shadow_turns=enabled,
                      variant="baseline" if baseline else "controlled", max_steps=max_steps,
                      max_same_read=1, reliability_harness=reliable)
    session.run_id = "fixture-run"
    if hasattr(session.state, "session_id"):
        session.state.session_id = "fixture-session"
    return session, backend


def identify(session, backend):
    for name, args in (("find_user_id_by_email", {"email": "aftersales@example.test"}),
                       ("get_user_details", {"user_id": "ext_user"}),
                       ("get_order_details", {"order_id": "#EXT001"})):
        backend.next = action(name, **args)
        reply = session.turn(U.text("My email is aftersales@example.test."))
        observed = session.execute(reply.tool_calls[0])
        backend.next = A.text("Checked.")
        session.turn(observed)


def propose_return(session, backend, args=None, text="Return ext_item_0."):
    backend.next = action(RETURN, **(args or ARGS))
    return session.turn(U.text(text))


def strip_timing(value):
    if isinstance(value, dict):
        return {k: strip_timing(v) for k, v in value.items() if k != "elapsed_seconds"}
    if isinstance(value, list):
        return [strip_timing(v) for v in value]
    return value


def scenario(enabled, kind):
    session, backend = new_session(enabled, baseline=kind == "baseline")
    if kind == "baseline":
        backend.next = A.text("Which item?")
        session.turn(U.text("Please help."))
        return session
    identify(session, backend)
    if kind == "read_budget":
        backend.next = action("get_order_details", order_id="#EXT001")
        reply = session.turn(U.text("Check it again."))
        observed = session.execute(reply.tool_calls[0])
        assert session.stop_reason == "REPEATED_READ_LIMIT"
        session.state.messages.append(observed)  # Existing driver behavior.
        return session
    if kind in {"handoff", "handoff_failed"}:
        backend.next = action("transfer_to_human_agents", summary="Customer asks for a human")
        reply = session.turn(U.text("Please transfer me."))
        observed = session.execute(reply.tool_calls[0], fault="empty" if kind.endswith("failed") else None)
        session.turn(observed)
        return session
    propose_return(session, backend)
    if kind == "pending":
        return session
    if kind == "denied":
        backend.next = A.text("I will not submit the return.")
        session.turn(U.text("No, do not proceed."))
        return session
    if kind == "changed":
        propose_return(session, backend, ARGS | {"item_ids": ["ext_item_1"]}, "Return ext_item_1 instead; ask me again.")
    approved = session.turn(U.text("yes"))
    observed = session.execute(approved.tool_calls[0], fault="timeout_after" if kind == "unknown" else None)
    session.turn(observed)
    if kind in {"unknown", "additional_request"}:
        backend.next = A.text("Please clarify the additional request.")
        session.turn(U.text("I have another question before we finish."))
    return session


@pytest.mark.parametrize("kind", ["normal", "pending", "denied", "changed", "unknown",
                                 "additional_request", "handoff", "handoff_failed", "read_budget", "baseline"])
def test_shadow_on_off_preserves_entire_legacy_record_state_and_counters(kind):
    off, on = scenario(False, kind), scenario(True, kind)
    left, right = off.record("SCRIPTED_USER_STOP"), on.record("SCRIPTED_USER_STOP")
    assert "turn_decisions" not in left
    shadow = right.pop("turn_decisions")
    assert strip_timing(left) == strip_timing(right)
    assert off.state.model_dump() == on.state.model_dump()
    assert off.counts == on.counts
    assert off.steps == on.steps
    assert shadow and all(row["mode"] == "SHADOW" for row in shadow)
    assert all(row["task_success"] == row["case_complete"] == "NOT_EVALUATED" for row in shadow)


def test_verified_operation_waits_for_user_and_does_not_prevent_new_input():
    session = scenario(True, "normal")
    decision = session.turn_decisions[-1]
    assert decision["action"] == "WAIT_USER"
    assert decision["facts"]["operation_status"] == "SUCCEEDED"
    previous_calls, previous_steps = len(session.model_calls), session.steps
    session.backend.next = A.text("What else would you like to change?")
    reply = session.turn(U.text("There is another issue with a different item."))
    assert reply.content == "What else would you like to change?"
    assert session.steps == previous_steps + 1 and len(session.model_calls) == previous_calls + 1
    assert session.turn_decisions[-1]["facts"]["operation_status"] is None
    assert session.stop_reason is None


def test_unknown_and_user_stop_remain_separate_axes():
    session = scenario(True, "unknown")
    assert session.turn_decisions[-1]["action"] == "RECONCILE"
    snapshot = session.record("USER_STOP")["turn_decisions"][-1]
    assert snapshot["action"] == "STOP" and snapshot["reason"] == "USER_STOP"
    assert snapshot["facts"]["unknown_writes"] == snapshot["facts"]["locked_orders"] == 1
    assert len([e for e in session.executions if e["call"]["name"] == RETURN]) == 1


def test_baseline_does_not_invent_controller_facts():
    session = scenario(True, "baseline")
    facts = session.turn_decisions[-1]["facts"]
    assert facts["guard_mode"] == "OFF"
    for field in ("pending_confirmation", "pending_calls", "unknown_writes", "locked_orders", "handoff_requested", "operation_status"):
        assert facts[field] is None


def test_handoff_request_and_failed_receipt_do_not_claim_transfer_success():
    session = scenario(True, "handoff_failed")
    proposed, returned = session.turn_decisions[-2:]
    assert proposed["action"] == "CONTINUE_TOOLS"
    assert proposed["facts"]["pending_calls"] == 1
    assert returned["action"] == "HANDOFF"
    assert returned["reason"] == "HANDOFF_REQUESTED_NOT_TASK_SUCCESS"
    assert returned["facts"]["operation_status"] is None
    assert "could not be verified" in session.state.messages[-1].content


def test_record_is_observational_and_does_not_accumulate_terminal_snapshots():
    session = scenario(True, "pending")
    before = (deepcopy(session.turn_decisions), session.state.model_dump(), dict(session.counts), session.steps)
    first, second = session.record("USER_STOP"), session.record("USER_STOP")
    assert strip_timing(first) == strip_timing(second)
    assert len(first["turn_decisions"]) == len(before[0]) + 1
    assert before == (session.turn_decisions, session.state.model_dump(), dict(session.counts), session.steps)
    first["turn_decisions"][0]["facts"]["guard_mode"] = "MUTATED_EXPORT"
    assert session.turn_decisions[0]["facts"]["guard_mode"] == "ENFORCE"


@pytest.mark.parametrize("enabled", [False, True])
def test_checkpoint_restore_preserves_flag_history_and_pending_confirmation(tmp_path, enabled):
    session = scenario(enabled, "pending")
    checkpoint = tmp_path / "session.json"
    before_history = deepcopy(session.turn_decisions)
    before_state = session.state.model_dump()
    session.checkpoint(checkpoint, "fixture-config")
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    if enabled:
        assert saved["payload"]["record"]["turn_decisions"][-1]["action"] == "PAUSE"
    else:
        assert "shadow_turns" not in saved["payload"]
    restored = Session.restore(checkpoint, "fixture-config", proposer=ScriptedProposer())
    assert restored.shadow_turns is enabled
    assert restored.turn_decisions == before_history
    assert restored.state.model_dump() == before_state
    assert restored.stop_reason is None
    calls = len(restored.model_calls)
    approved = restored.turn(U.text("yes"))
    observed = restored.execute(approved.tool_calls[0])
    restored.turn(observed)
    assert restored.state.plans[-1].status == "SUCCEEDED"
    assert len(restored.model_calls) == calls  # The host confirmation/receipt path does not call a model.


def test_cli_pause_callback_failure_is_not_a_successful_pause(tmp_path, monkeypatch):
    session = scenario(True, "pending")
    monkeypatch.setattr("builtins.input", lambda _: "/pause")

    def failed_budget_sidecar(_):
        raise OSError("Synthetic budget-sidecar failure")

    with pytest.raises(OSError, match="Synthetic"):
        _interactive_loop(session, tmp_path, "fixture-config", on_pause=failed_budget_sidecar)
    assert (tmp_path / "session.json").exists()
    final = json.loads((tmp_path / "episode.json").read_text(encoding="utf-8"))
    assert final["completion"]["stop_reason"] == "RUNTIME_ERROR:OSError"
    assert final["turn_decisions"][-1]["action"] == "STOP"
    assert final["turn_decisions"][-1]["reason"] == "RUNTIME_ERROR_UNCLASSIFIED"
    assert session.stop_reason is None


@pytest.mark.parametrize("interruption", [EOFError, KeyboardInterrupt])
def test_cli_interruption_is_recorded_without_new_calls(tmp_path, monkeypatch, interruption):
    session, _ = new_session(True)

    def interrupted(_):
        raise interruption()

    monkeypatch.setattr("builtins.input", interrupted)
    assert _interactive_loop(session, tmp_path, "fixture") == "USER_INTERRUPTED"
    final = json.loads((tmp_path / "episode.json").read_text(encoding="utf-8"))
    assert final["turn_decisions"][-1]["reason"] == "USER_INTERRUPTED"
    assert not session.model_calls and not session.executions


def test_cli_quit_does_not_turn_shadow_into_a_controller(tmp_path, monkeypatch):
    session, _ = new_session(True)
    monkeypatch.setattr("builtins.input", lambda _: "/quit")
    assert _interactive_loop(session, tmp_path, "fixture") == "USER_STOP"
    final = json.loads((tmp_path / "episode.json").read_text(encoding="utf-8"))
    assert final["turn_decisions"][-1]["action"] == "STOP"
    assert session.stop_reason is None and not session.turn_decisions


def test_dialogue_user_stop_can_be_recorded_without_changing_legacy_driver():
    session, backend = new_session(True)
    backend.next = A.text("What do you need?")
    run_dialogue(session, "Hello", lambda _: "/stop")
    assert len(session.model_calls) == 1
    assert session.stop_reason is None
    assert session.record("USER_STOP")["turn_decisions"][-1]["action"] == "STOP"


def test_step_budget_and_model_exception_keep_original_failure_path():
    session, backend = new_session(True, max_steps=1)
    backend.next = A.text("Please clarify.")
    session.turn(U.text("Hello"))
    with pytest.raises(RuntimeError, match="Step budget reached"):
        session.turn(U.text("Continue"))
    assert session.record()["turn_decisions"][-1]["reason"] == "BUDGET_EXHAUSTED"
    assert len(session.model_calls) == 1

    def failure(**kwargs):
        raise LookupError("PRIVATE_FAILURE_CANARY")

    session, _ = new_session(True, backend=failure)
    with pytest.raises(LookupError, match="PRIVATE_FAILURE_CANARY"):
        session.turn(U.text("Hello"))
    final = session.record("RUNTIME_ERROR:LookupError")
    assert final["turn_decisions"][-1]["reason"] == "RUNTIME_ERROR_UNCLASSIFIED"
    assert "PRIVATE_FAILURE_CANARY" not in json.dumps(final["turn_decisions"])
    assert final["model_calls"][0]["error_type"] == "LookupError"


@pytest.mark.parametrize("reliable,expected_calls", [(False, 1), (True, 2)])
def test_shadow_does_not_add_empty_response_retries(reliable, expected_calls):
    sessions = []
    for enabled in (False, True):
        session, backend = new_session(enabled, reliable=reliable)
        backend.next = A.text("")
        if reliable:
            from agent.local_backend import EmptyModelResponse
            with pytest.raises(EmptyModelResponse):
                session.turn(U.text("Hello"))
        else:
            session.turn(U.text("Hello"))
        assert len(session.model_calls) == expected_calls
        sessions.append(session)
    assert strip_timing(sessions[0].model_calls) == strip_timing(sessions[1].model_calls)
    if not reliable:
        assert sessions[1].turn_decisions[-1]["reason"] == "EMPTY_RESPONSE_NO_AUTOMATIC_RETRY"


def test_shadow_input_whitelist_excludes_hidden_goal_or_db_canaries():
    session, backend = new_session(True)
    session.hidden_task = {"goal": "HIDDEN_GOAL_CANARY"}
    session.env.hidden_evaluation = {"expected": "HIDDEN_DB_CANARY"}
    backend.next = A.text("Please explain the problem.")
    session.turn(U.text("Hello"))
    evidence = json.dumps(session.turn_decisions)
    assert "HIDDEN_GOAL_CANARY" not in evidence and "HIDDEN_DB_CANARY" not in evidence
    assert "HIDDEN_GOAL_CANARY" not in json.dumps(session.model_calls)
    assert "HIDDEN_DB_CANARY" not in json.dumps(session.model_calls)
    assert set(session.turn_decisions[-1]["facts"]) == {
        "reply_kind", "pending_confirmation", "pending_calls", "unknown_writes", "locked_orders",
        "handoff_requested", "operation_status", "controller_decision", "guard_mode",
    }


def test_shadow_preserves_exported_sft_targets_masks_and_token_labels(tmp_path):
    candidates = []
    for enabled in (False, True):
        record = scenario(enabled, "normal").record("SCRIPTED_USER_STOP")
        folder = tmp_path / ("on" if enabled else "off")
        folder.mkdir()
        source = folder / "source.json"
        source.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        report = export_decisions(source, folder / "decisions")
        rows = [json.loads((folder / "decisions" / row["sample_path"]).read_text(encoding="utf-8"))
                for row in report["decisions"] if "sample_path" in row]
        candidates.append(rows)
    assert len(candidates[0]) == len(candidates[1]) == 7
    for old, new in zip(*candidates, strict=True):
        for field in ("system_policy", "messages", "tools", "raw_model_output", "host_intervention"):
            assert old[field] == new[field]
        assert [m["loss_mask"] for m in new["messages"]] == [0] * (len(new["messages"]) - 1) + [1]
        tokenizer = CharacterTokenizer()
        old_batch = tokenize_row(tokenizer, build_chat(old), old["tools"], 50000)
        new_batch = tokenize_row(tokenizer, build_chat(new), new["tools"], 50000)
        assert old_batch is not None and new_batch is not None
        assert old_batch == new_batch
        assert any(label != -100 for label in new_batch["labels"])
        assert not new["training_release_allowed"]
