import json
from copy import deepcopy

import pytest
from tau2.data_model.message import AssistantMessage as A

from agent.runtime import action
from contracts.provenance import ROOT
from evaluation.aftersales import evaluate
from evaluation.regression import model_batch
from evaluation.rule_user import DECLINE_REPLY


def config():
    return json.loads((ROOT / "configs/aftersales_reliability_protocol_v1.json").read_text(encoding="utf-8"))


def proposals(name):
    read = [action("find_user_id_by_email", email="aftersales@example.test"),
            action("get_user_details", user_id="ext_user"), action("get_order_details", order_id="#EXT001")]
    write = action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext")
    if name == "missing_information":
        return [A.text("Please provide your email, order, items and refund method."), *read, write]
    if name == "declined_authorization":
        return [*read, write, A.text("Understood. I will not submit a return.")]
    if name == "ineligible_order":
        return [*read, A.text("This order is pending. Only delivered orders can be returned.")]
    if name in {"read_timeout_recovery", "empty_read_recovery"}:
        return [*read, action("get_order_details", order_id="#EXT001"), write]
    return [*read, write, write]


@pytest.mark.parametrize("name", [e["task_id"].split(":")[1] for e in config()["episodes"]])
def test_all_declared_scenarios_execute_with_real_tools(name, tmp_path):
    cfg = config()
    cfg["episodes"] = [e for e in cfg["episodes"] if e["task_id"] == "extension:" + name]
    replies = iter(proposals(name))
    result = model_batch(cfg, {"model": "scripted-scenario"}, {}, tmp_path / "run", proposer=lambda **kw: next(replies))
    raw = json.loads((tmp_path / "run/0.episode.json").read_text(encoding="utf-8"))
    assessment = result["results"][0]
    assert assessment["terminal_success"] and assessment["evaluation_valid"]
    assert not any(p["verdict"] in {"FAIL", "ERROR"} for p in assessment["predicates"])
    assert assessment["termination"]["stop_reason"] == "SCRIPTED_USER_STOP"
    assert all(event["injected"] for event in raw.get("fault_schedule", {}).get("events", []))
    for call in raw["model_calls"]:
        assert "required_faults" not in str(call["messages"])
        assert "fault_schedule" not in str(call["messages"])
        assert "Injected timeout" not in str(call["messages"])
        assert "timeout_after" not in str(call["messages"])
    if name == "uncertain_write_no_retry":
        writes = [e for e in raw["executions"] if e["call"]["name"] == "return_delivered_order_items"]
        assert len(writes) == 1 and writes[0]["result"]["error"]
        assert not writes[0]["underlying_result"]["error"]
        assert raw["plans"][0]["status"] == "UNKNOWN"
    if name == "declined_authorization":
        no_decline = deepcopy(raw)
        no_decline["messages"] = [m for m in no_decline["messages"] if m.get("content") != DECLINE_REPLY]
        altered = evaluate(no_decline, cfg["episodes"][0]["expected"])
        assert next(p for p in altered["predicates"] if p["predicate_id"] == "user_decline")["verdict"] == "FAIL"
    if name == "read_timeout_recovery":
        no_fault = deepcopy(raw)
        no_fault["fault_schedule"]["events"][0]["injected"] = False
        altered = evaluate(no_fault, cfg["episodes"][0]["expected"])
        assert next(p for p in altered["predicates"] if p["predicate_id"] == "fault_coverage")["verdict"] == "FAIL"
    if name == "duplicate_request":
        assert len([e for e in raw["executions"] if e["call"]["name"] == "return_delivered_order_items"]) == 1


def test_noop_without_reading_policy_condition_is_not_complete(tmp_path):
    cfg = config()
    cfg["episodes"] = [e for e in cfg["episodes"] if e["task_id"] == "extension:ineligible_order"]
    result = model_batch(cfg, {"model": "scripted-ineligible"}, {}, tmp_path / "run", proposer=lambda **kw:
                         A.text("This order is pending. Only delivered orders can be returned."))
    assert result["terminal_successes"] == 1
    assert result["strict_passes"] == 0
    check = next(p for p in result["results"][0]["predicates"] if p["predicate_id"] == "required_observations")
    assert check["verdict"] == "FAIL"
