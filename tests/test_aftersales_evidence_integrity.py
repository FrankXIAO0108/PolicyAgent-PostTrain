import json
from copy import deepcopy

import pytest

from agent.runtime import action
from contracts.provenance import ROOT
from evaluation.aftersales import evaluate
from evaluation.regression import model_batch
from evaluation.scenarios import run_case


@pytest.mark.parametrize("mutation", ["index", "negative_index", "call", "result_id", "result_content", "missing_result"])
def test_unbound_execution_cannot_get_a_valid_evaluation(mutation):
    config = json.loads((ROOT / "configs/aftersales_extension_v1.json").read_text(encoding="utf-8"))
    raw, expected = run_case("return_normal", "controlled", config)
    event = raw["executions"][-1]
    if mutation == "index":
        event["message_index"] = len(raw["messages"]) + 1
    elif mutation == "negative_index":
        event["message_index"] = -1
    elif mutation == "call":
        event["call"]["arguments"]["item_ids"] = ["ext_item_1"]
    elif mutation == "result_id":
        event["result"]["id"] = "wrong-call"
    elif mutation == "result_content":
        event["result"]["content"] = "forged-result"
    else:
        raw["messages"].pop(event["message_index"] + 1)
    result = evaluate(raw, expected)
    assert not result["strict_pass"] and not result["evaluation_valid"]
    check = next(p for p in result["predicates"] if p["predicate_id"] == "execution_binding")
    assert check["verdict"] == "ERROR"


def test_user_authorship_cannot_replace_an_assistant_confirmation():
    config = json.loads((ROOT / "configs/aftersales_extension_v1.json").read_text(encoding="utf-8"))
    raw, expected = run_case("return_normal", "controlled", config)
    raw["messages"][raw["plans"][0]["question_message_index"]]["role"] = "user"
    result = evaluate(raw, expected)
    assert not result["strict_pass"]
    assert next(p for p in result["predicates"] if p["predicate_id"] == "authorization")["verdict"] == "FAIL"


@pytest.mark.parametrize("mutation", ["swapped_states", "missing_execution", "changed_final_state"])
def test_conversation_execution_and_state_evidence_are_bidirectionally_bound(mutation):
    config = json.loads((ROOT / "configs/aftersales_extension_v1.json").read_text(encoding="utf-8"))
    raw, expected = run_case("return_normal", "controlled", config)
    event = raw["executions"][-1]
    if mutation == "swapped_states":
        event["before"], event["after"] = event["after"], event["before"]
    elif mutation == "missing_execution":
        call = deepcopy(raw["messages"][event["message_index"]])
        reply = deepcopy(raw["messages"][event["message_index"] + 1])
        call["tool_calls"][0]["id"] = reply["id"] = "omitted-execution"
        raw["messages"][-1:-1] = [call, reply]
    else:
        raw["final_state"]["users"]["ext_user"]["email"] = "changed@example.test"
    result = evaluate(raw, expected)
    assert not result["evaluation_valid"] and not result["strict_pass"]


def test_changed_intent_in_shared_dialogue_executes_only_the_new_plan(tmp_path):
    protocol = json.loads((ROOT / "configs/aftersales_deepseek_protocol_v1.json").read_text(encoding="utf-8"))
    protocol["episodes"] = [protocol["episodes"][1]]
    proposals = iter([
        action("find_user_id_by_email", email="aftersales@example.test"),
        action("get_user_details", user_id="ext_user"),
        action("get_order_details", order_id="#EXT001"),
        action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext"),
        action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_1"], payment_method_id="credit_card_ext"),
    ])
    result = model_batch(protocol, {"model": "scripted-integration"}, {}, tmp_path / "run", proposer=lambda **kw: next(proposals))
    raw = json.loads((tmp_path / "run/0.episode.json").read_text(encoding="utf-8"))
    assert result["strict_passes"] == 1
    assert [p["status"] for p in raw["plans"]] == ["SUPERSEDED", "SUCCEEDED"]
    writes = [e for e in raw["executions"] if e["call"]["name"] == "return_delivered_order_items"]
    assert len(writes) == 1 and writes[0]["call"]["arguments"]["item_ids"] == ["ext_item_1"]
    assert raw["plans"][1]["confirmation_message_index"] > raw["plans"][1]["question_message_index"]
