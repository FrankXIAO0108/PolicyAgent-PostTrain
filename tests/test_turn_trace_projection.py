"""Shadow control-flow evidence stays private and never becomes a task verdict."""
from copy import deepcopy
import importlib.util
import json

import pytest
from tau2.data_model.message import AssistantMessage, UserMessage

from agent.runtime import Session, extension_environment
from agent.turn_decision import TurnFacts, finish_turn
from contracts.provenance import ROOT
from contracts.trace import resolve_ref, verify_sources
from evaluation.trace_projection import project_source, public_model_views
from tests.test_trace_projection import goalbench_record, session_record


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def shadow():
    return finish_turn(TurnFacts(reply_kind="TEXT", guard_mode="ENFORCE"))


def test_live_session_shadow_projects_bound_private_control_flow(tmp_path):
    session = Session(extension_environment(), task_id="extension:SIMULATED-shadow-trace",
                      proposer=lambda **kwargs: AssistantMessage.text("Please clarify."), shadow_turns=True)
    session.turn(UserMessage.text("Help me with my order."))
    record = session.record("USER_STOP")
    assert len(record["turn_decisions"]) == 2
    path = save(tmp_path / "episode.json", record)
    original = path.read_bytes()
    bundle = project_source(path)
    events = [event for event in bundle.events if event.kind == "turn_decision"]
    assert len(events) == len(record["turn_decisions"])
    for index, event in enumerate(events):
        assert event.origin == "HARNESS" and event.visibility == "RUNTIME_PRIVATE"
        assert event.payload["shadow"] is True
        assert event.payload["task_success"] == "NOT_EVALUATED"
        assert event.payload["case_complete"] == "NOT_EVALUATED"
        assert event.source_refs[0].pointer == f"/turn_decisions/{index}"
        assert resolve_ref(event.source_refs[0]) == record["turn_decisions"][index]
        assert event.caused_by == []  # No invented link to an earlier model generation.
    verify_sources(bundle)
    assert path.read_bytes() == original
    assert not any(event.origin == "VERIFIER" for event in events)


@pytest.mark.parametrize("version", [1, 2])
def test_goalbench_runtime_shadow_uses_runtime_pointer(tmp_path, version):
    record = goalbench_record(version)
    record["runtime"]["turn_decisions"] = [shadow()]
    path = save(tmp_path / "episode.json", record)
    bundle = project_source(path)
    events = [event for event in bundle.events if event.kind == "turn_decision"]
    assert len(events) == 1
    assert events[0].source_refs[0].pointer == "/runtime/turn_decisions/0"
    assert resolve_ref(events[0].source_refs[0]) == record["runtime"]["turn_decisions"][0]
    assert events[0].payload["task_success"] == "NOT_EVALUATED"
    assert events[0].origin == "HARNESS"


@pytest.mark.parametrize("field,value", [
    ("schema_version", "shadow-turn-v99"), ("mode", "ENFORCE"), ("task_success", True),
    ("case_complete", "PASS"), ("action", "PASS"), ("reason", ""), ("facts", None),
])
def test_bad_shadow_contract_cannot_be_projected_as_control_flow(tmp_path, field, value):
    record = session_record()
    decision = shadow()
    decision[field] = value
    record["turn_decisions"] = [decision]
    with pytest.raises(ValueError, match="[Ss]hadow|turn_decisions"):
        project_source(save(tmp_path / "episode.json", record))


@pytest.mark.parametrize("invalid", [None, {}, ["not-a-record"]])
def test_present_shadow_field_requires_an_explicit_list(tmp_path, invalid):
    record = session_record()
    record["turn_decisions"] = invalid
    with pytest.raises(ValueError, match="turn_decisions"):
        project_source(save(tmp_path / "episode.json", record))


def test_shadow_stop_and_private_canary_do_not_enter_public_model_request(tmp_path):
    record = session_record()
    decision = shadow()
    decision["private_evidence"] = "SIMULATED_PRIVATE_SHADOW_CANARY"
    record["turn_decisions"] = [decision]
    path = save(tmp_path / "episode.json", record)
    bundle = project_source(path)
    assert "SIMULATED_PRIVATE_SHADOW_CANARY" not in json.dumps(public_model_views(bundle))
    assert bundle.manifest.review_status == "NOT_REVIEWED"
    assert bundle.manifest.training_release_allowed is False


def test_missing_shadow_field_keeps_prior_projection_exactly(tmp_path):
    before = ROOT / "output/harness_phase4_20261008/before/evaluation/trace_projection.py"
    if not before.is_file():
        pytest.skip("Optional frozen pre-Phase4 projector snapshot unavailable")
    spec = importlib.util.spec_from_file_location("phase4_before_turn_projection", before)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    record = session_record()
    assert "turn_decisions" not in record
    path = save(tmp_path / "old.json", record)
    assert old.project_source(path).model_dump() == project_source(path).model_dump()


def test_shadow_record_does_not_create_model_or_evaluator_calls(tmp_path):
    record = session_record()
    old = project_source(save(tmp_path / "old.json", record))
    with_shadow = deepcopy(record)
    with_shadow["turn_decisions"] = [shadow(), finish_turn(TurnFacts(), driver_stop_reason="USER_STOP")]
    new = project_source(save(tmp_path / "new.json", with_shadow))
    assert [event.kind for event in old.events] == [event.kind for event in new.events if event.kind != "turn_decision"]
    assert sum(event.kind == "model_request" for event in new.events) == 1
    assert all(event.payload["task_success"] == "NOT_EVALUATED" for event in new.events if event.kind == "turn_decision")
