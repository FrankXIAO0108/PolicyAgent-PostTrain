"""Model-decision candidates preserve genuine proposal context without granting release."""
from copy import deepcopy
import hashlib
import json

import pytest
from tau2.data_model.message import UserMessage

from agent.dialogue import run_dialogue
from agent.runtime import Session, action, extension_environment
from contracts.provenance import ROOT, digest, save
from posttrain.cli import main
from posttrain.decisions import _validate_history, export_decisions
from src.training.run_teacher_sft import build_chat
from evaluation.rule_user import RuleUser


def episode_record(*, mixed=False, fail_last=False):
    episode = json.loads((ROOT / "configs/aftersales_local_smoke_v1.json").read_text())["episodes"][0]
    first = action("find_user_id_by_email", email="aftersales@example.test")
    if mixed:
        first.content = "I will check the account."
    proposals = [first, action("get_user_details", user_id="ext_user"),
                 action("get_order_details", order_id="#EXT001")]
    if not fail_last:
        proposals.append(action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"],
                                payment_method_id="credit_card_ext"))
    replies = iter(proposals)
    session = Session(extension_environment(), task_id=episode["task_id"], model="scripted-decision-fixture",
                      proposer=lambda **kw: next(replies))
    user = RuleUser(episode["user_policy"])
    try:
        run_dialogue(session, episode["opening"], user.reply)
    except StopIteration:
        assert fail_last
    return session.record(user.stop_reason)


def export(raw, tmp_path):
    source = tmp_path / "source.json"
    save(source, raw)
    return export_decisions(source, tmp_path / "decisions")


def test_pending_rows_target_raw_write_proposal_before_host_confirmation(tmp_path):
    raw = episode_record()
    report = export(raw, tmp_path)
    assert report["model_call_count"] == report["pending_count"] == 4
    assert report["blocked_count"] == report["needs_correction_count"] == 0
    assert not report["sft_release_allowed"] and report["source_split"] == "UNKNOWN"
    assert report["source_sha256"] == hashlib.sha256((tmp_path / "source.json").read_bytes()).hexdigest()
    assert len(report["export_code_sha256"]) == 2 and "export-decisions" in report["reproduction_command"]
    for entry in report["decisions"]:
        path = tmp_path / "decisions" / entry["sample_path"]
        assert entry["sample_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        row = json.loads(path.read_text(encoding="utf-8"))
        call = raw["model_calls"][entry["model_call_index"]]
        assert row["raw_model_output"] == call["output"] and row["tools"] == call["tools"]
        assert row["input_sha256"] == digest(call["messages"])
        assert row["output_sha256"] == digest(call["output"])
        assert row["tools_sha256"] == digest(call["tools"])
        assert row["system_policy"] == call["messages"][0]["content"]
        assert [m["loss_mask"] for m in row["messages"]] == [0] * (len(row["messages"]) - 1) + [1]
        assert row["messages"][-1]["origin"] == "MODEL"
        assert row["status"] == "PENDING_REVIEW" and not row["training_release_allowed"]
        assert row["group_ids"] == report["group_ids"] and row["split"] is None
        assert row["tool_arguments_format"] == "object"
        assert build_chat(row)[-1]["tool_calls"][0]["function"]["arguments"] == call["output"]["tool_calls"][0]["arguments"]
    final = json.loads((tmp_path / "decisions/3.decision.json").read_text(encoding="utf-8"))
    assert final["host_intervention"]["decision"] == "AWAITING_CONFIRMATION"
    assert final["messages"][-1]["tool_calls"][0]["name"] == "return_delivered_order_items"
    assert not any("Please review proposal" in (m.get("content") or "") for m in final["messages"])
    assert final["messages"][1]["origin"] == "MODEL_TOOL_REISSUED"


def test_mixed_raw_proposal_is_quarantined_without_silent_text_loss(tmp_path):
    raw = episode_record(mixed=True)
    report = export(raw, tmp_path)
    assert report["model_call_count"] == 4 and report["pending_count"] == 3
    entry = report["decisions"][0]
    assert entry["status"] == "NEEDS_CORRECTION" and entry["reasons"] == ["MIXED_TEXT_AND_TOOL_TARGET"]
    assert entry["output_sha256"] == digest(raw["model_calls"][0]["output"])
    assert entry["host_intervention"]["narration_suppressed"]
    assert "sample_path" not in entry and not (tmp_path / "decisions/0.decision.json").exists()
    next_row = json.loads((tmp_path / "decisions/1.decision.json").read_text(encoding="utf-8"))
    assert next_row["messages"][1]["origin"] == "MODEL_NORMALIZED"


def test_error_call_stays_in_index_denominator(tmp_path):
    raw = episode_record(fail_last=True)
    report = export(raw, tmp_path)
    assert report["model_call_count"] == 4 and report["pending_count"] == 3 and report["blocked_count"] == 1
    entry = report["decisions"][-1]
    assert entry["status"] == "BLOCKED"
    assert set(entry["reasons"]) == {"MODEL_CALL_ERROR", "MISSING_MODEL_OUTPUT"}
    assert entry["model_call_index"] == 3 and "sample_path" not in entry


def test_incomplete_call_is_blocked_even_if_saved_output_exists(tmp_path):
    raw = episode_record()
    raw["model_calls"][0]["backend_receipt"] = {"response": {"choices": [{"finish_reason": "length"}]}}
    report = export(raw, tmp_path)
    assert report["decisions"][0]["reasons"] == ["INCOMPLETE_MODEL_OUTPUT"]
    assert report["model_call_count"] == 4 and report["blocked_count"] == 1


@pytest.mark.parametrize("mutation", ["context", "system", "extra_system", "output", "tools", "drop_call"])
def test_tampered_or_incomplete_lineage_cannot_export(tmp_path, mutation):
    raw = episode_record()
    if mutation == "context":
        raw["model_calls"][0]["messages"][1]["content"] += " changed"
    elif mutation == "system":
        raw["model_calls"][0]["messages"][0]["content"] += " changed"
    elif mutation == "extra_system":
        raw["model_calls"][0]["messages"].insert(1, deepcopy(raw["model_calls"][0]["messages"][0]))
    elif mutation == "output":
        raw["model_calls"][0]["output"]["tool_calls"][0]["arguments"]["email"] = "someone@example.test"
    elif mutation == "tools":
        raw["model_calls"][0]["tools"] = []
    else:
        raw["model_calls"].pop(1)
        raw["cost"]["model_calls"] -= 1  # Even a forged count cannot hide an unbound controller proposal.
    with pytest.raises(ValueError):
        export(raw, tmp_path)
    assert not (tmp_path / "decisions").exists()


@pytest.mark.parametrize("field,value", [("usage_role", "TRAIN"), ("final_holdout", True),
                                       ("source_split", "TEST"), ("split", "VALIDATION"),
                                       ("inference_mode", "RECORDED_REPLAY")])
def test_source_scope_gates_remain_closed(tmp_path, field, value):
    raw = episode_record()
    raw[field] = value
    with pytest.raises(ValueError):
        export(raw, tmp_path)


def test_replay_receipt_cannot_hide_behind_missing_top_level_marker(tmp_path):
    raw = episode_record()
    raw["model_calls"][0]["backend_receipt"] = {"backend": "recorded_replay"}
    with pytest.raises(ValueError, match="replay"):
        export(raw, tmp_path)


def test_normalized_protocol_adapter_output_is_not_a_raw_native_target(tmp_path):
    raw = episode_record()
    raw["model_calls"][0]["backend_receipt"] = {"input_protocol": "trl_respond_to_user_v1"}
    with pytest.raises(ValueError, match="Non-native"):
        export(raw, tmp_path)


def test_blocked_write_is_only_a_pending_raw_decision_not_success_label(tmp_path):
    proposal = action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext")
    session = Session(extension_environment(), task_id="extension:blocked", model="scripted-decision-fixture",
                      proposer=lambda **kw: proposal)
    session.turn(UserMessage.text("Return ext_item_0 from #EXT001."))
    raw = session.record()
    report = export(raw, tmp_path)
    entry = report["decisions"][0]
    assert entry["status"] == "PENDING_REVIEW" and entry["host_intervention"]["decision"] == "BLOCKED"
    assert not raw["executions"] and not report["training_release_allowed"]


def test_serial_history_rejects_the_old_positional_result_rebinding_counterexample():
    def call(identifier):
        return {"role": "assistant", "tool_calls": [{"id": identifier, "name": "read", "arguments": {}}]}
    with pytest.raises(ValueError, match="non-immediate"):
        _validate_history([{"role": "user", "content": "read"}, call("a"), call("b"),
                           {"role": "tool", "id": "a", "content": "A"}, {"role": "tool", "id": "b", "content": "B"}])


def test_cli_export_decisions(tmp_path, capsys):
    source = tmp_path / "source.json"
    save(source, episode_record())
    assert main(["export-decisions", "--source", str(source), "--output-dir", str(tmp_path / "cli")]) == 0
    assert json.loads(capsys.readouterr().out)["pending_count"] == 4


@pytest.mark.parametrize("name,payload", [
    ("manifest.json", {"final_holdout": True}),
    ("lineage.json", {"usage_role": "EVALUATION"}),
    ("lineage.json", {"source_split": "TEST"}),
    ("manifest.json", {"config": {"scope": "FINAL_HOLDOUT"}}),
    ("manifest.json", {"info": {"final_holdout": True}}),
    ("lineage.json", {"final_holdout": 0}),
    ("lineage.json", {"task_ids": ["extension:another-task"]}),
])
def test_explicit_sidecar_holdout_or_conflict_blocks_all_output(tmp_path, name, payload):
    save(tmp_path / name, payload)
    with pytest.raises(ValueError, match="metadata"):
        export(episode_record(), tmp_path)
    assert not (tmp_path / "decisions").exists()


def test_absent_sidecars_remain_pending_and_explicitly_unverified(tmp_path):
    report = export(episode_record(), tmp_path)
    verification = report["source_metadata_verification"]
    assert verification["status"] == "SIDECAR_METADATA_INCOMPLETE"
    assert verification["missing_sidecars"] == ["manifest.json", "lineage.json"]
    assert not verification["human_review_verified"] and report["source_refs"] == []


def test_consistent_sidecars_are_metadata_checks_not_review(tmp_path):
    raw = episode_record()
    config = {"scope": "PROJECT_EXTENSION_DEVELOPMENT", "episodes": [{"task_id": raw["task_id"]}]}
    save(tmp_path / "manifest.json", {"config": config, "config_sha256": digest(config), "task_ids": [raw["task_id"]]})
    save(tmp_path / "lineage.json", {"usage_role": "DEVELOPMENT", "source_split": "UNKNOWN", "task_ids": [raw["task_id"]]})
    report = export(raw, tmp_path)
    assert report["source_metadata_verification"]["status"] == "DECLARED_METADATA_CONSISTENT"
    assert not report["source_metadata_verification"]["human_review_verified"]
    assert all(r["verification"] == "DECLARED_METADATA_CONSISTENT_NOT_REVIEWED" for r in report["source_refs"])


def test_conflicting_sidecar_task_lists_and_config_hash_are_rejected(tmp_path):
    raw = episode_record()
    save(tmp_path / "manifest.json", {"task_ids": [raw["task_id"]]})
    save(tmp_path / "lineage.json", {"task_ids": [raw["task_id"], "extension:other"]})
    with pytest.raises(ValueError, match="disagree"):
        export(raw, tmp_path)


def test_source_manifest_config_hash_cannot_cover_different_protocol(tmp_path):
    save(tmp_path / "manifest.json", {"config": {"scope": "PROJECT_EXTENSION_DEVELOPMENT"}, "config_sha256": "wrong"})
    with pytest.raises(ValueError, match="hash differs"):
        export(episode_record(), tmp_path)


def test_selected_protocol_episode_cannot_hide_holdout_marker(tmp_path):
    raw = episode_record()
    save(tmp_path / "manifest.json", {"config": {"scope": "PROJECT_EXTENSION_DEVELOPMENT",
                                                "episodes": [{"task_id": raw["task_id"], "final_holdout": True}]}})
    with pytest.raises(ValueError, match="holdout"):
        export(raw, tmp_path)
