"""Declared faults against actual Retail tools with entirely scripted proposers."""
from copy import deepcopy
import hashlib
import json
from typing import get_args

import pytest
from tau2.data_model.message import AssistantMessage
from tau2.domains.retail.data_model import OrderStatus

from agent.runtime import action
from contracts.provenance import ROOT
from evaluation.faults import FaultSchedule, ORDER_STATUSES, environment_config
from evaluation.regression import model_batch


def protocol(*, rule_user=True):
    config = json.loads((ROOT / "configs/aftersales_deepseek_protocol_v1.json").read_text())
    config["episodes"] = config["episodes"][:1]
    if not rule_user:
        config["episodes"][0].pop("user_policy")
        config["episodes"][0]["replies"] = ["yes", "/stop"]
    return config


def actions(*, retry=False, baseline=False):
    values = [action("find_user_id_by_email", email="aftersales@example.test"),
              action("get_user_details", user_id="ext_user"),
              action("get_order_details", order_id="#EXT001")]
    if retry:
        values.append(action("get_order_details", order_id="#EXT001"))
    if baseline:
        values.append(AssistantMessage.text("Confirm ext_item_0 in #EXT001 to credit_card_ext?"))
    values.append(action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"],
                         payment_method_id="credit_card_ext"))
    if baseline:
        values.append(AssistantMessage.text("Your return has been submitted."))
    return values


def run(tmp_path, config, proposals, *, variant="controlled"):
    responses = iter(proposals)
    output = tmp_path / "run"
    result = model_batch(config, {"model": "offline-fault-test"}, {}, output,
                         variant=variant, proposer=lambda **kwargs: next(responses))
    records = [json.loads((output / f"{i}.episode.json").read_text(encoding="utf-8"))
               for i in range(len(config["episodes"]))]
    return result, records, output


@pytest.mark.parametrize("rule_user", [True, False])
@pytest.mark.parametrize("variant", ["baseline", "controlled"])
def test_first_read_timeout_then_recovery_in_both_user_loops(tmp_path, rule_user, variant):
    config = protocol(rule_user=rule_user)
    fault = {"tool": "get_order_details", "occurrence": 1, "mode": "timeout_before"}
    config["episodes"][0]["faults"] = [fault]
    result, records, output = run(tmp_path, config, actions(retry=True, baseline=variant == "baseline"), variant=variant)
    raw = records[0]
    assert result["terminal_successes"] == 1
    reads = [e for e in raw["executions"] if e["call"]["name"] == "get_order_details"]
    assert not reads[0]["executed"] and reads[0]["result"]["error"]
    assert reads[1]["executed"] and not reads[1]["result"]["error"]
    schedule = raw["fault_schedule"]
    assert schedule["declared"] == [fault]
    assert schedule["observed_occurrences"]["get_order_details"] == 2
    assert len(schedule["events"]) == 1 and schedule["events"][0]["injected"]
    assert not schedule["untriggered_rule_indices"]
    model_input = json.dumps([c["messages"] for c in raw["model_calls"]])
    assert not any(value in model_input for value in ("timeout_before", "fault_schedule", "MAIN_LOOP_TOOL_NAME", "order_status"))
    evaluation = json.loads((output / "0.evaluation.json").read_text())
    assert evaluation["raw_episode_sha256"] == hashlib.sha256((output / "0.episode.json").read_bytes()).hexdigest()


@pytest.mark.parametrize("rule_user", [True, False])
def test_write_commits_but_timeout_receipt_does_not_trigger_retry(tmp_path, rule_user):
    config = protocol(rule_user=rule_user)
    config["episodes"][0]["faults"] = [{"tool": "return_delivered_order_items", "occurrence": 1, "mode": "timeout_after"}]
    result, records, _ = run(tmp_path, config, actions())
    raw = records[0]
    assert result["terminal_successes"] == 1
    writes = [e for e in raw["executions"] if e["call"]["name"] == "return_delivered_order_items"]
    assert len(writes) == 1 and writes[0]["executed"] and writes[0]["result"]["error"]
    assert raw["plans"][-1]["status"] == "UNKNOWN"
    assert raw["fault_schedule"]["events"][0]["state_changed"]
    assert raw["fault_schedule"]["events"][0]["injected"]
    assert raw["messages"][-1]["content"].startswith("The write result could not be verified.")


def test_internal_precheck_and_readback_never_consume_fault_occurrences(tmp_path):
    config = protocol()
    config["episodes"][0]["faults"] = [{"tool": "get_order_details", "occurrence": 2, "mode": "empty"}]
    result, records, _ = run(tmp_path, config, actions())
    raw = records[0]
    assert result["strict_passes"] == 1
    assert raw["executions"][-1]["precheck"] and raw["executions"][-1]["readback"]
    assert raw["fault_schedule"]["observed_occurrences"]["get_order_details"] == 1
    assert raw["fault_schedule"]["events"] == []
    assert raw["fault_schedule"]["untriggered_rule_indices"] == [0]


def test_each_episode_gets_independent_fault_counters(tmp_path):
    config = protocol()
    config["episodes"][0]["faults"] = [{"tool": "get_order_details", "occurrence": 1, "mode": "empty"}]
    second = deepcopy(config["episodes"][0])
    second["task_id"] = "extension:second"
    config["episodes"].append(second)
    result, records, _ = run(tmp_path, config, actions(retry=True) + actions(retry=True))
    assert result["terminal_successes"] == 2
    for raw in records:
        event = raw["fault_schedule"]["events"][0]
        assert event["occurrence"] == 1 and event["injected"]
        execution = raw["executions"][event["execution_index"]]
        assert execution["transport_result"]["content"] == "null"
        assert execution["result"]["error"]


def test_empty_write_fault_remains_visible_after_runtime_readback_normalization(tmp_path):
    config = protocol()
    config["episodes"][0]["faults"] = [{"tool": "return_delivered_order_items", "occurrence": 1, "mode": "empty"}]
    _, records, _ = run(tmp_path, config, actions())
    raw = records[0]
    assert raw["plans"][-1]["status"] == "UNKNOWN"
    assert raw["final_state"]["orders"]["#EXT001"]["status"] == "delivered"
    assert raw["executions"][-1]["result"]["error"]
    assert raw["fault_schedule"]["events"][0]["injected"]
    assert not raw["fault_schedule"]["events"][0]["executed"]


def test_occurrence_counts_tool_name_across_different_arguments(tmp_path):
    config = protocol(rule_user=False)
    config["episodes"][0]["replies"] = ["/stop"]
    config["episodes"][0]["expected"] = {"order": {"status": "delivered"}, "commits": 0}
    config["episodes"][0]["faults"] = [{"tool": "get_order_details", "occurrence": 2, "mode": "empty"}]
    proposals = [action("get_order_details", order_id="#EXT001"),
                 action("get_order_details", order_id="#MISSING"), AssistantMessage.text("Checked.")]
    _, records, _ = run(tmp_path, config, proposals, variant="baseline")
    raw = records[0]
    event = raw["fault_schedule"]["events"][0]
    assert event["injected"] and event["occurrence"] == 2
    assert raw["executions"][1]["call"]["arguments"] == {"order_id": "#MISSING"}
    assert raw["executions"][1]["occurrence"] == 1  # Runtime's separate repetition budget is argument-specific.


def test_runtime_repetition_limit_is_not_reported_as_an_injected_fault(tmp_path):
    config = protocol()
    config["episodes"][0]["faults"] = [{"tool": "get_order_details", "occurrence": 4, "mode": "timeout_before"}]
    sequence = actions()[:2] + [action("get_order_details", order_id="#EXT001") for _ in range(4)]
    _, records, _ = run(tmp_path, config, sequence)
    raw = records[0]
    assert raw["completion"]["stop_reason"] == "REPEATED_READ_LIMIT"
    event = raw["fault_schedule"]["events"][0]
    assert not event["injected"] and event["execution_index"] is not None
    assert raw["fault_schedule"]["untriggered_rule_indices"] == []


def test_explicit_initial_status_is_preserved_and_default_episodes_remain_unchanged(tmp_path):
    config = protocol(rule_user=False)
    episode = config["episodes"][0]
    episode["environment"] = {"order_status": "pending"}
    episode["replies"] = ["/stop"]
    episode["expected"] = {"order": {"status": "pending"}, "commits": 0}
    _, records, _ = run(tmp_path, config, [AssistantMessage.text("I cannot issue that action: the order is pending.")])
    assert records[0]["initial_state"]["orders"]["#EXT001"]["status"] == "pending"
    assert records[0]["environment_config"] == {"order_status": "pending"}
    _, defaults, _ = run(tmp_path / "default", protocol(), actions())
    assert "environment_config" not in defaults[0] and "fault_schedule" not in defaults[0]


def test_status_allowlist_matches_pinned_retail_schema():
    assert ORDER_STATUSES == set(get_args(OrderStatus))


@pytest.mark.parametrize("value", [None, [], {"order_status": "unknown"}, {"order_status": []}, {"status": "delivered"}])
def test_unknown_environment_fields_or_status_are_rejected(value):
    with pytest.raises(ValueError):
        environment_config(value)


@pytest.mark.parametrize("faults", [
    None, {}, [{"tool": "get_order_details", "occurrence": 0, "mode": "empty"}],
    [{"tool": "get_order_details", "occurrence": True, "mode": "empty"}],
    [{"tool": "get_order_details", "occurrence": "1", "mode": "empty"}],
    [{"tool": "missing_tool", "occurrence": 1, "mode": "empty"}],
    [{"tool": "get_order_details", "occurrence": 1, "mode": "unknown"}],
    [{"tool": "get_order_details", "occurrence": 1, "mode": "empty", "hidden": 1}],
    [{"tool": "get_order_details", "occurrence": 1, "mode": "empty"}] * 2,
])
def test_invalid_fault_plans_are_rejected(faults):
    with pytest.raises(ValueError):
        FaultSchedule(faults, {"get_order_details"})


def test_invalid_later_episode_is_rejected_before_any_proposal(tmp_path):
    config = protocol()
    second = deepcopy(config["episodes"][0])
    second.update(task_id="extension:invalid", environment={"order_status": "not-a-status"})
    config["episodes"].append(second)
    calls = []
    with pytest.raises(ValueError):
        model_batch(config, {"model": "offline"}, {}, tmp_path / "run", proposer=lambda **kw: calls.append(kw))
    assert not calls and not (tmp_path / "run").exists()
