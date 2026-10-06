import json
from copy import deepcopy

import pytest
from tau2.data_model.message import UserMessage

from agent.local_backend import chat_messages
from agent.runtime import Session, action, extension_environment
from contracts.provenance import ROOT, save
from evaluation.regression import model_batch
from evaluation.replay import RecordedProposer, ReplayMismatch, normalized_messages, replay
from posttrain.data import export_candidate


@pytest.fixture
def recorded(tmp_path):
    protocol = json.loads((ROOT / "configs/aftersales_local_smoke_v1.json").read_text())
    protocol["episodes"] = protocol["episodes"][:1]
    class Recorder:
        def __init__(self):
            self.outputs = iter([
                action("find_user_id_by_email", email="aftersales@example.test"),
                action("get_user_details", user_id="ext_user"),
                action("get_order_details", order_id="#EXT001"),
                action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext"),
            ])
        def __call__(self, **kwargs):
            self.last_receipt = {"request": {"messages": chat_messages(kwargs["messages"]),
                                            "tools": [t.openai_schema for t in kwargs["tools"]]}}
            return next(self.outputs)
    source = tmp_path / "source"
    model_batch(protocol, {"model": "fixture-model", "temperature": 0.0, "seed": 300}, {}, source, proposer=Recorder())
    return source


def test_replay_reexecutes_real_tools_without_new_inference(recorded, tmp_path):
    report = replay(recorded / "0.episode.json", recorded / "manifest.json", tmp_path / "replayed")
    assert report["new_api_calls"] == 0 and report["matched_proposals"] == 4
    assert report["strict_passes"] == 1
    raw = json.loads((tmp_path / "replayed/0.episode.json").read_text())
    assert raw["inference_mode"] == "RECORDED_REPLAY" and raw["new_model_calls"] == 0
    assert raw["cost"]["tokens"] is None
    with pytest.raises(ValueError, match="not a new training"):
        export_candidate(raw, tmp_path / "replayed/0.episode.json", tmp_path / "candidate.json")


def test_changed_context_fails_instead_of_reusing_answer(recorded):
    backend = RecordedProposer(recorded / "0.episode.json")
    session = Session(extension_environment(), task_id="extension:changed", model="fixture-model", proposer=backend)
    with pytest.raises(ReplayMismatch, match="context differs"):
        session.turn(UserMessage.text("Different user request."))
    assert backend.index == 0 and not session.executions


def test_changed_model_and_tool_schema_fail(recorded):
    backend = RecordedProposer(recorded / "0.episode.json")
    session = Session(extension_environment(), task_id="extension:changed", model="different-model", proposer=backend)
    opening = backend.record["messages"][0]["content"]
    with pytest.raises(ReplayMismatch, match="Model identity"):
        session.turn(UserMessage.text(opening))


def test_holdout_rejected(recorded, tmp_path):
    raw = json.loads((recorded / "0.episode.json").read_text())
    raw["final_holdout"] = True
    save(tmp_path / "holdout.json", raw)
    with pytest.raises(ValueError, match="development"):
        RecordedProposer(tmp_path / "holdout.json")


def test_transformed_checkpoint_output_cannot_be_replayed_as_native(recorded, tmp_path):
    raw = json.loads((recorded / "0.episode.json").read_text())
    raw["model_calls"][0]["backend_receipt"]["input_protocol"] = "trl_respond_to_user_v1"
    save(tmp_path / "adapted.json", raw)
    with pytest.raises(ValueError, match="transformed checkpoint"):
        RecordedProposer(tmp_path / "adapted.json")


def test_direct_session_replay_cannot_be_exported_as_new_model_data(recorded, tmp_path):
    from agent.dialogue import run_dialogue
    from evaluation.rule_user import RuleUser
    backend = RecordedProposer(recorded / "0.episode.json")
    manifest = json.loads((recorded / "manifest.json").read_text(encoding="utf-8"))
    episode = manifest["config"]["episodes"][0]
    session = Session(extension_environment(), task_id=episode["task_id"], model=backend.record["model"], proposer=backend)
    run_dialogue(session, episode["opening"], RuleUser(episode["user_policy"]).reply)
    raw = session.record()
    assert raw["inference_mode"] == "RECORDED_REPLAY"
    save(tmp_path / "raw.json", raw)
    with pytest.raises(ValueError, match="not a new training"):
        export_candidate(raw, tmp_path / "raw.json", tmp_path / "candidate.json")


def test_only_tool_ids_and_argument_encoding_are_normalized():
    original = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "old", "function": {"name": "lookup", "arguments": '{"id":"a"}'}}]},
        {"role": "tool", "content": "observed value", "tool_call_id": "old"}]
    changed = deepcopy(original)
    changed[0]["tool_calls"][0]["id"] = "new"
    changed[0]["tool_calls"][0]["function"]["arguments"] = {"id": "a"}
    changed[1]["tool_call_id"] = "new"
    assert normalized_messages(original) == normalized_messages(changed)
    changed[1]["content"] = "different observation"
    assert normalized_messages(original) != normalized_messages(changed)


def test_unbound_and_duplicate_tool_ids_rejected():
    with pytest.raises(ReplayMismatch, match="Unbound"):
        normalized_messages([{"role": "tool", "content": "x", "tool_call_id": "absent"}])
    m = {"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "read", "arguments": {}}}]}
    with pytest.raises(ReplayMismatch, match="Duplicate"):
        normalized_messages([m, m])
