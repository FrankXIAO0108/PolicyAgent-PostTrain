"""Coverage must be supported by actual runtime application, not an asserted event."""
from copy import deepcopy

import pytest
from tau2.data_model.message import AssistantMessage

from agent.dialogue import run_dialogue
from agent.runtime import Session, action, extension_environment
from evaluation.faults import FaultSchedule
from evaluation.scenario_checks import faults


def executed_record(*, repetition_limit=3, distinct_arguments=False):
    requirement = {"tool": "get_order_details", "occurrence": 2, "mode": "timeout_before"}
    proposals = [action("get_order_details", order_id="#EXT001"),
                 action("get_order_details", order_id="#MISSING" if distinct_arguments else "#EXT001"),
                 AssistantMessage.text("Checked.")]
    for index, proposal in enumerate(proposals):
        for call in proposal.tool_calls or []:
            call.id = f"offline-{index}"
    responses = iter(proposals)
    session = Session(extension_environment(), task_id="extension:fault-integrity", variant="baseline",
                      proposer=lambda **kwargs: next(responses), max_same_read=repetition_limit)
    schedule = FaultSchedule([requirement], {tool.name for tool in session.env.get_tools()})
    run_dialogue(session, "Please check my order.", lambda response: "/stop",
                 execute_tool=lambda call: schedule.execute(session, call))
    record = session.record("SCRIPTED_USER_STOP")
    record["fault_schedule"] = schedule.record()
    return record, requirement


@pytest.fixture
def applied():
    return executed_record()


def test_actual_fault_has_coverage_and_name_based_ordinal():
    record, requirement = executed_record(distinct_arguments=True)
    assert record["executions"][1]["occurrence"] == 1
    assert record["executions"][1]["fault_applied"] is True
    passed, evidence = faults(record, [requirement])
    assert passed and evidence[0]["execution_indices"] == [1]


def test_claimed_injection_cannot_override_runtime_repetition_gate():
    record, requirement = executed_record(repetition_limit=1)
    assert record["completion"]["stop_reason"] == "REPEATED_READ_LIMIT"
    assert record["executions"][1]["fault"] == "timeout_before"
    assert record["executions"][1]["fault_applied"] is False
    record["fault_schedule"]["events"][0]["injected"] = True
    assert not faults(record, [requirement])[0]


def test_read_fault_cannot_be_relabelled_as_write_fault(applied):
    record, requirement = deepcopy(applied)
    requirement["tool"] = "return_delivered_order_items"
    record["fault_schedule"]["declared"][0]["tool"] = requirement["tool"]
    record["fault_schedule"]["events"][0]["tool"] = requirement["tool"]
    assert record["executions"][1]["call"]["name"] == "get_order_details"
    assert not faults(record, [requirement])[0]


def test_actual_execution_name_cannot_disagree_with_the_event(applied):
    record, requirement = deepcopy(applied)
    record["executions"][1]["call"]["name"] = "return_delivered_order_items"
    assert not faults(record, [requirement])[0]


def test_renumbering_the_declaration_and_event_cannot_change_actual_occurrence(applied):
    record, requirement = deepcopy(applied)
    requirement["occurrence"] = 1
    record["fault_schedule"]["declared"][0]["occurrence"] = 1
    record["fault_schedule"]["events"][0]["occurrence"] = 1
    assert not faults(record, [requirement])[0]


@pytest.mark.parametrize("field,value", [
    ("injected", 1), ("occurrence", True), ("execution_index", True),
    ("execution_index", -1), ("execution_index", 99), ("execution_index", 0),
    ("rule_index", True), ("rule_index", -1), ("rule_index", 99),
    ("call_id", "another-call"), ("executed", True), ("state_changed", True),
])
def test_corrupted_event_fields_cannot_supply_coverage(applied, field, value):
    record, requirement = deepcopy(applied)
    record["fault_schedule"]["events"][0][field] = value
    assert not faults(record, [requirement])[0]


def test_declared_rule_must_match_the_selected_event(applied):
    record, requirement = deepcopy(applied)
    record["fault_schedule"]["declared"][0]["mode"] = "empty"
    assert not faults(record, [requirement])[0]


def test_fault_applied_requires_boolean_true(applied):
    record, requirement = deepcopy(applied)
    record["executions"][1]["fault_applied"] = 1
    assert not faults(record, [requirement])[0]
