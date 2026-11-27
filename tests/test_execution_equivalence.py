"""Phase 3 old/new execution equivalence on scripted real in-memory Retail tools.

This is an engineering comparison, not a model evaluation or human approval.
IDs and message timestamps are fixed; only elapsed time and new check metadata
are omitted from the full legacy-record comparison. No API or disk DB is used.
"""
from copy import deepcopy
from datetime import datetime
import importlib.util
import json
import sys
from unittest.mock import patch

import pytest
from tau2.data_model.message import AssistantMessage as A, UserMessage as U

import agent
import agent.aftersales
import agent.stateful
from agent.runtime import Session, ScriptedProposer, action, extension_environment
from contracts.provenance import ROOT


BEFORE = ROOT / "output/harness_execution_phase3_20261008/before/agent"
RETURN = "return_delivered_order_items"
RETURN_ARGS = {"order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"}
MODIFY_ARGS = {"order_id": "#EXT001", "item_ids": ["ext_item_0"],
               "new_item_ids": ["ext_item_1"], "payment_method_id": "credit_card_ext"}


@pytest.fixture(autouse=True)
def freeze_message_time(monkeypatch):
    import tau2.utils.utils as utils
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 8, 12, 0, 0, tzinfo=tz)
    monkeypatch.setattr(utils, "datetime", FixedDateTime)


def load_before(filename, name):
    path = BEFORE / filename
    if not path.is_file():
        pytest.skip("Optional Phase 3 immutable before snapshot is unavailable")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def before_runtime():
    old_state = load_before("stateful.py", "phase3_before_stateful")
    with patch.dict(sys.modules, {"agent.stateful": old_state}), patch.object(agent, "stateful", old_state):
        old_after = load_before("aftersales.py", "phase3_before_aftersales")
    with patch.dict(sys.modules, {"agent.aftersales": old_after}), patch.object(agent, "aftersales", old_after):
        old_runtime = load_before("runtime.py", "phase3_before_runtime")
    # A same-process import must never let both branches use the new schema gate.
    assert old_after.AftersalesAgent.__mro__[1] is old_state.StatefulRetailAgent
    assert old_runtime.AftersalesAgent is old_after.AftersalesAgent
    assert old_runtime.AftersalesAgent is not agent.aftersales.AftersalesAgent
    return old_runtime


def legacy_fields(value):
    """Only execution-row top-level metadata is additive; nested evidence stays."""
    value = deepcopy(value)
    if isinstance(value, dict) and isinstance(value.get("executions"), list):
        for row in value["executions"]:
            row.pop("execution_checks", None)
    return without_elapsed(value)


def without_elapsed(value):
    if isinstance(value, dict):
        return {key: without_elapsed(item) for key, item in value.items() if key != "elapsed_seconds"}
    if isinstance(value, list):
        return [without_elapsed(item) for item in value]
    return value


def create(runtime_class, *, status="delivered", baseline=False, reliable=False, read_mutation=False):
    env = extension_environment(status)
    env.tools.db.products["ext_product"].variants["ext_item_1"].price = 30.0
    backend = ScriptedProposer()
    session = runtime_class(env, task_id="extension:SIMULATED-execution-equivalence",
                            variant="baseline" if baseline else "controlled", proposer=backend,
                            model="SIMULATED-scripted-proposals", reliability_harness=reliable)
    session.run_id = "SIMULATED-run-fixed"
    if hasattr(session.state, "session_id"):
        session.state.session_id = "SIMULATED-state-fixed"
    native_calls = []
    original = env.get_response
    def observed(call):
        native_calls.append(call.model_dump(mode="json"))
        if read_mutation and call.name == "get_order_details":
            # Explicit adversarial environment fault, not a new tool policy.
            env.tools.db.users["ext_user"].name.first_name = "SIMULATED_READ_MUTATION"
        return original(call)
    env.get_response = observed
    return session, backend, native_calls


def read_facts(session, backend, *, product=False, empty_order=False):
    reads = [("find_user_id_by_email", {"email": "aftersales@example.test"}),
             ("get_user_details", {"user_id": "ext_user"}),
             ("get_order_details", {"order_id": "#EXT001"})]
    if product:
        reads.append(("get_product_details", {"product_id": "ext_product"}))
    for name, args in reads:
        backend.next = action(name, **args)
        proposal = session.turn(U.text("My email is aftersales@example.test."))
        assert proposal.tool_calls
        result = session.execute(proposal.tool_calls[0], fault="empty" if empty_order and name == "get_order_details" else None)
        backend.next = A.text("Facts received.")
        session.turn(result)


def perform(runtime_class, scenario):
    pending = scenario in {"cancel", "modify", "price_changed", "baseline_off"}
    session, backend, native_calls = create(runtime_class, status="pending" if pending else "delivered",
        baseline=scenario == "baseline_off", reliable=scenario in {"modify", "price_changed"},
        read_mutation=scenario == "read_mutation")
    errors = []
    if scenario == "baseline_off":
        backend.next = action("cancel_pending_order", order_id="#EXT001", reason="no longer needed")
        call = session.turn(U.text("Cancel my order.")).tool_calls[0]
        result = session.execute(call)
        backend.next = A.text("SIMULATED baseline reply.")
        session.turn(result)
    else:
        read_facts(session, backend, product=scenario in {"modify", "price_changed"},
                   empty_order=scenario == "empty_read")
        if scenario in {"empty_read", "read_mutation"}:
            pass
        elif scenario == "cross_user":
            backend.next = action("get_user_details", user_id="another-user")
            assert not session.turn(U.text("Read the other user's account.")).tool_calls
        else:
            name = "cancel_pending_order" if scenario == "cancel" else "modify_pending_order_items" if scenario in {"modify", "price_changed"} else RETURN
            args = ({"order_id": "#EXT001", "reason": "no longer needed"} if scenario == "cancel"
                    else MODIFY_ARGS if scenario in {"modify", "price_changed"} else RETURN_ARGS)
            backend.next = action(name, **(args | {"unexpected": True} if scenario == "invalid_schema" else args))
            question = session.turn(U.text("Please make this change."))
            assert not question.tool_calls
            if scenario != "invalid_schema":
                if scenario == "changed_intent":
                    backend.next = action(RETURN, **(RETURN_ARGS | {"item_ids": ["ext_item_1"]}))
                    new_question = session.turn(U.text("Actually return only ext_item_1."))
                    assert not new_question.tool_calls
                call = session.turn(U.text("yes")).tool_calls[0]
                if scenario == "order_changed":
                    session.env.tools.db.orders["#EXT001"].status = "cancelled"
                if scenario == "price_changed":
                    session.env.tools.db.products["ext_product"].variants["ext_item_1"].price = 90.0
                if scenario == "altered_call":
                    altered = call.model_copy(deep=True, update={"arguments": args | {"item_ids": ["ext_item_1"]}})
                    with pytest.raises(ValueError) as rejected:
                        session.execute(altered)
                    errors.append((type(rejected.value).__name__, str(rejected.value)))
                else:
                    original = session.env.get_response
                    if scenario in {"empty_readback", "precheck_timeout", "readback_timeout"}:
                        def disrupted(candidate):
                            if candidate.id.endswith("precheck") and scenario == "precheck_timeout":
                                raise TimeoutError("SIMULATED private transport")
                            if candidate.id.endswith("readback") and scenario == "readback_timeout":
                                raise TimeoutError("SIMULATED private transport")
                            response = original(candidate)
                            return response.model_copy(update={"content": "null"}) if candidate.id.endswith("readback") and scenario == "empty_readback" else response
                        session.env.get_response = disrupted
                    fault = scenario if scenario in {"timeout_before", "timeout_after"} else None
                    result = session.execute(call, fault=fault)
                    backend.next = A.text("SIMULATED result consumed.")
                    session.turn(result)
                    if scenario == "duplicate_call":
                        with pytest.raises(ValueError) as rejected:
                            session.execute(call)
                        errors.append((type(rejected.value).__name__, str(rejected.value)))
    return session.record("SIMULATED_END"), native_calls, errors


SCENARIOS = ["return", "cancel", "modify", "changed_intent", "order_changed", "price_changed",
             "empty_read", "empty_readback", "precheck_timeout", "readback_timeout", "timeout_before", "timeout_after",
             "duplicate_call", "altered_call", "cross_user", "read_mutation", "invalid_schema", "baseline_off"]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_old_new_execution_and_all_legacy_evidence_are_equal(before_runtime, scenario):
    old_record, old_native, old_errors = perform(before_runtime.Session, scenario)
    new_record, new_native, new_errors = perform(Session, scenario)
    # Do not strip or renumber call IDs: sequence/arguments/IDs must really match.
    assert new_native == old_native
    assert new_errors == old_errors
    assert legacy_fields(new_record) == legacy_fields(old_record)
    assert [p["status"] for p in new_record.get("plans", [])] == [p["status"] for p in old_record.get("plans", [])]
    assert new_record["final_state"] == old_record["final_state"]
    assert [m.get("content") for m in new_record["messages"] if m["role"] == "assistant"] == [m.get("content") for m in old_record["messages"] if m["role"] == "assistant"]
    for key in ("tool_attempts", "precheck_calls", "readback_calls", "financial_precheck_calls", "model_calls"):
        assert new_record["cost"][key] == old_record["cost"][key]
    if scenario in {"return", "cancel", "modify", "changed_intent", "duplicate_call"}:
        assert new_record["plans"][-1]["status"] == "SUCCEEDED"
    if scenario == "changed_intent":
        assert [p["status"] for p in new_record["plans"]] == ["SUPERSEDED", "SUCCEEDED"]
        assert new_record["final_state"]["orders"]["#EXT001"]["return_items"] == ["ext_item_1"]
    if scenario in {"timeout_before", "timeout_after", "empty_readback", "precheck_timeout", "readback_timeout"}:
        assert new_record["plans"][-1]["status"] == "UNKNOWN"
        assert "#EXT001" in new_record["locked_orders"]
    if scenario in {"modify", "price_changed"}:
        assert new_record["cost"]["financial_precheck_calls"] == 2
    if scenario == "price_changed":
        assert new_record["plans"][-1]["status"] == "SUPERSEDED"
        assert not new_record["executions"][-1]["executed"]
    if scenario == "baseline_off":
        assert new_record["guard_mode"] == "OFF"
        assert new_record["final_state"]["orders"]["#EXT001"]["status"] == "cancelled"
        assert new_record["cost"]["precheck_calls"] == new_record["cost"]["readback_calls"] == 0


def test_controlled_execution_adds_check_metadata_without_changing_tool_arguments():
    session, backend, native = create(Session)
    backend.next = action("find_user_id_by_email", email="aftersales@example.test")
    call = session.turn(U.text("My email is aftersales@example.test.")).tool_calls[0]
    result = session.execute(call)
    assert not result.error and result.content == "ext_user"
    row = session.executions[-1]
    assert "execution_checks" in row
    json.dumps(row["execution_checks"], allow_nan=False)
    assert native == [call.model_dump(mode="json")]
    assert row["call"]["arguments"] == {"email": "aftersales@example.test"}


def test_comparison_does_not_discard_authorization_or_error_evidence():
    # Guard against accidentally making the oracle permissive while ignoring
    # new metadata. Only these two explicitly additive/nondeterministic keys go.
    value = {"executions": [{"call_id": "fixed", "timestamp": "fixed-time", "error": True,
             "before": {"x": 1, "execution_checks": "business field must survive"}, "after": {"x": 2},
             "result": {"content": "unknown"}, "execution_checks": {"new": True}, "elapsed_seconds": 1.0}]}
    assert legacy_fields(value) == {"executions": [{
        "call_id": "fixed", "timestamp": "fixed-time", "error": True,
        "before": {"x": 1, "execution_checks": "business field must survive"},
        "after": {"x": 2}, "result": {"content": "unknown"},
    }]}
