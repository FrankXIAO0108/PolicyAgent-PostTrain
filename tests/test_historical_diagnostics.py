from copy import deepcopy
import json

import pytest
from tau2.data_model.message import ToolCall

from agent.runtime import extension_environment
from contracts.json_io import canonical_json_sha256
from evaluation.historical_replay import diagnose
from evaluation.historical_diagnostics import check_scope, observations, offline, run


def trajectory():
    env = extension_environment()
    initial = {"agent": env.tools.db.model_dump(mode="json")}
    messages = [{"role": "user", "content": "Return ext_item_0 from #EXT001."}]
    steps = [("find_user_id_by_email", {"email": "aftersales@example.test"}),
             ("get_user_details", {"user_id": "ext_user"}), ("get_order_details", {"order_id": "#EXT001"}),
             ("return_delivered_order_items", {"order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"})]
    trace = []
    for i, (name, arguments) in enumerate(steps):
        if i == 3:
            messages += [{"role": "assistant", "content": "Confirm return ext_item_0 from #EXT001 to credit_card_ext?"},
                         {"role": "user", "content": "Yes, please proceed."}]
        call = ToolCall(id=f"c{i}", name=name, arguments=arguments)
        mi = len(messages)
        messages.append({"role": "assistant", "tool_calls": [call.model_dump(mode="json")]})
        reply = env.get_response(call).model_dump(mode="json")
        messages.append(reply)
        trace.append({"message_index": mi, "call_id": call.id, "name": name, "arguments": arguments,
                      "result": {"content": reply["content"], "error": bool(reply["error"])}})
    return messages, initial, {"agent": env.tools.db.model_dump(mode="json")}, trace


def test_original_actions_replay_and_preview_do_not_change_history():
    messages, _, final, _ = trajectory()
    before = deepcopy(messages)
    result = diagnose(messages, {}, extension_environment(), final)
    assert result["replay_all_observations_match"] and result["replay_final_state_matches_recorded"]
    assert result["tool_trace"][-1]["shadow_preview"]["status"] == "PRECONDITIONS_ACCEPTED_NOT_AUTHORIZATION"
    assert result["write_attempts"] == 1 and result["new_model_calls"] == 0
    assert messages == before
    assert result["state_changes"] and "before" in result["state_changes"][0]


def test_changed_observation_stops_before_later_write():
    messages, _, final, _ = trajectory()
    order = next(m for m in messages if m.get("role") == "tool" and m["id"] == "c2")
    data = json.loads(order["content"])
    data["status"] = "cancelled"
    order["content"] = json.dumps(data)
    env = extension_environment()
    result = diagnose(messages, {}, env, final)
    assert not result["replay_all_observations_match"]
    assert result["tool_trace"][-1]["replay"] == "NOT_REPLAYED"
    assert env.tools.db.orders["#EXT001"].status == "delivered"
    assert result["replay_final_state_matches_recorded"] is None


def test_missing_result_cannot_be_invented_or_executed():
    messages, _, _, _ = trajectory()
    messages = [m for m in messages if not (m.get("role") == "tool" and m.get("id") == "c0")]
    result = diagnose(messages, {}, extension_environment())
    assert result["tool_trace"][0]["replay"] == "UNBOUND_OBSERVATION"
    assert not result["replay_all_observations_match"]


def test_missing_confirmation_remains_review_not_proven_model_failure():
    messages, _, _, _ = trajectory()
    messages = [m for m in messages if m.get("content") != "Yes, please proceed."]
    result = diagnose(messages, {}, extension_environment())
    finding = next(f for f in result["findings"] if f["code"] == "AUTHORIZATION_REVIEW")
    assert finding["certainty"] == "REVIEW"
    assert result["first_finding_is_proven_root_cause"] is False


def test_eos_without_a_tool_has_no_invented_action_or_model_intent():
    result = diagnose([{"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Help"}],
                      {"stop_reason": "MODEL_EOS_BEFORE_USER_STOP"}, extension_environment())
    assert result["tool_attempts"] == 0
    assert "NO_EXECUTED_TOOL_BEFORE_EOS" in result["finding_counts"]


def test_repeated_failed_read_is_detected_and_reproduced():
    env = extension_environment()
    messages = [{"role": "user", "content": "Find a minimum."}]
    for index in range(3):
        call = ToolCall(id=f"bad-{index}", name="calculate", arguments={"expression": "min(1,2)"})
        messages += [{"role": "assistant", "tool_calls": [call.model_dump(mode="json")]},
                     env.get_response(call).model_dump(mode="json")]
    result = diagnose(messages, {}, extension_environment())
    assert result["replay_all_observations_match"]
    assert result["finding_counts"]["TOOL_ERROR_DETAIL"] == 3
    assert result["finding_counts"]["REPEATED_FAILED_READ"] == 2


def test_readback_after_write_is_not_a_redundant_read():
    messages, _, final, _ = trajectory()
    from tau2.domains.retail.data_model import RetailDB
    env = extension_environment()
    env.tools.db = RetailDB.model_validate(final["agent"])
    call = ToolCall(id="readback", name="get_order_details", arguments={"order_id": "#EXT001"})
    messages += [{"role": "assistant", "tool_calls": [call.model_dump(mode="json")]}, env.get_response(call).model_dump(mode="json")]
    result = diagnose(messages, {}, extension_environment())
    assert result["replay_all_observations_match"]
    assert "REPEATED_IDENTICAL_READ" not in result["finding_counts"]


def test_new_guard_prerequisite_is_not_an_original_tool_failure():
    messages, _, final, _ = trajectory()
    messages = [m for m in messages if not (m.get("role") == "assistant" and
                (m.get("tool_calls") or [{}])[0].get("name") == "get_user_details") and not (m.get("role") == "tool" and m.get("id") == "c1")]
    result = diagnose(messages, {}, extension_environment(), final)
    assert result["replay_all_observations_match"] and result["replay_final_state_matches_recorded"]
    assert result["finding_counts"]["SHADOW_PRECONDITION_BLOCK"] == 1
    assert "TOOL_ERROR" not in result["finding_counts"]


def test_holdout_metadata_and_ids_are_rejected_but_quoted_text_is_not():
    with pytest.raises(ValueError):
        check_scope({"info": {"final_holdout": True}}, "raw", set())
    with pytest.raises(ValueError):
        check_scope({}, "raw", {"5"}, ["5"])
    check_scope({"messages": [{"content": "final_holdout=true"}]}, "raw", set())


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def source_fixture(tmp_path):
    messages, initial, final, trace = trajectory()
    sidecar = {"task_id": "44", "rollout_stage": "FULL_TASK", "user_seed": 1, "initial_state": initial,
               "final_state": final, "tool_trace": trace}
    sidecar["evidence_sha256"] = canonical_json_sha256(sidecar)
    record = {"task_id": "44", "rollout_stage": "FULL_TASK", "user_seed": 1, "messages": messages,
              "completion": {"stop_reason": "USER_STOP_AND_MODEL_EOS"}, "reward": {"reward": 1},
              "evidence_sha256": sidecar["evidence_sha256"]}
    save(tmp_path / "raw.jsonl", record)
    # JSONL fixture must actually contain one JSON per line.
    (tmp_path / "raw.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (tmp_path / "env.jsonl").write_text(json.dumps(sidecar) + "\n", encoding="utf-8")
    save(tmp_path / "manifest.json", {"usage_role": "DEVELOPMENT"})
    save(tmp_path / "source_config.json", {})
    save(tmp_path / "holdout.json", {"task_ids": [5]})
    spec = {"id": "fixture", "root": str(tmp_path), "format": "rollout", "raw": "raw.jsonl", "evidence": "env.jsonl",
            "config": "source_config.json", "manifest": "manifest.json", "expected_records": 1, "task_ids": ["44"], "stage": "TEST_FIXTURE"}
    return record, sidecar, spec


def test_sidecar_tool_binding_mismatch_is_rejected(tmp_path):
    record, sidecar, spec = source_fixture(tmp_path)
    sidecar["tool_trace"][0]["arguments"] = {"email": "wrong"}
    sidecar["evidence_sha256"] = canonical_json_sha256({k: v for k, v in sidecar.items() if k != "evidence_sha256"})
    record["evidence_sha256"] = sidecar["evidence_sha256"]
    (tmp_path / "raw.jsonl").write_text(json.dumps(record) + "\n")
    (tmp_path / "env.jsonl").write_text(json.dumps(sidecar) + "\n")
    with pytest.raises(ValueError, match="tool evidence"):
        list(observations({"spec": spec, "root": tmp_path, "sources": [tmp_path / "raw.jsonl"], "task_ids": {"44"}}, set()))


def test_full_small_diagnostic_is_offline_and_preserves_sources(tmp_path):
    _, _, spec = source_fixture(tmp_path)
    cfg = tmp_path / "audit.json"
    save(cfg, {"scope": "HISTORICAL_DEVELOPMENT_DIAGNOSTICS_ONLY", "holdout_config": str(tmp_path / "holdout.json"), "groups": [spec]})
    with offline():
        result = run(cfg, tmp_path / "report")
    assert result["records"] == result["groups"]["fixture"]["replay_observation_matches"] == 1
    assert result["original_inputs_unchanged"] and result["model_calls"] == 0
    assert not result["training_release_allowed"]
    assert (tmp_path / "report/report.md").exists()
    with pytest.raises(FileExistsError):
        run(cfg, tmp_path / "report")


def test_failed_checker_keeps_original_reward_and_denominator(tmp_path, monkeypatch):
    from evaluation import historical_diagnostics as module
    _, _, spec = source_fixture(tmp_path)
    cfg = tmp_path / "audit.json"
    save(cfg, {"scope": "HISTORICAL_DEVELOPMENT_DIAGNOSTICS_ONLY", "holdout_config": str(tmp_path / "holdout.json"), "groups": [spec]})
    def failed(*args):
        raise RuntimeError("A checker failure is not a model failure")
    monkeypatch.setattr(module, "audit_case", failed)
    result = run(cfg, tmp_path / "report")
    assert result["records"] == result["groups"]["fixture"]["historical_reward_available"] == 1
    assert result["groups"]["fixture"]["historical_reward_one"] == 1
    assert result["groups"]["fixture"]["replay_errors"] == 1


def test_duplicate_task_cannot_hide_missing_task(tmp_path):
    for index in range(2):
        save(tmp_path / f"{index}.json", {"tasks": [{"id": "44"}], "simulations": [{"task_id": "44"}]})
    group = {"spec": {"format": "tau2", "expected_records": 2}, "sources": [tmp_path / "0.json", tmp_path / "1.json"], "task_ids": {"44", "113"}}
    with pytest.raises(ValueError, match="Duplicate SFT"):
        list(observations(group, set()))
