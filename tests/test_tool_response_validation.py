"""Malformed successful reads must be recoverable errors, not negative business facts."""
import json

import pytest
from tau2.data_model.message import AssistantMessage as A, ToolCall, ToolMessage, UserMessage as U

from agent.runtime import Session, ScriptedProposer, action, extension_environment
from agent.tool_response import validate_read_response


@pytest.mark.parametrize("name,arguments", [
    ("get_order_details", {"order_id": "#EXT001"}),
    ("get_user_details", {"user_id": "ext_user"}),
    ("get_product_details", {"product_id": "ext_product"}),
    ("get_item_details", {"item_id": "ext_item_0"}),
])
def test_public_read_contract_preserves_valid_data_and_rejects_wrong_entity(name, arguments):
    env = extension_environment()
    call = ToolCall(id="read", name=name, arguments=arguments)
    result = env.get_response(call)
    assert validate_read_response(call, result) is result
    data = json.loads(result.content)
    data[next(iter(arguments))] = "other_entity"
    wrong = result.model_copy(update={"content": json.dumps(data)})
    checked = validate_read_response(call, wrong)
    assert checked.error and checked.id == call.id
    assert "no entity facts were established" in checked.content
    assert "other_entity" not in checked.content


@pytest.mark.parametrize("content", ["null", "", "{}", "[]", "not JSON", '{"order_id":"#EXT001"}'])
def test_invalid_success_is_read_error_without_inventing_not_found(content):
    call = ToolCall(id="read", name="get_order_details", arguments={"order_id": "#EXT001"})
    result = ToolMessage(role="tool", id=call.id, content=content)
    checked = validate_read_response(call, result)
    assert checked.error
    assert "retry this read" in checked.content
    assert result.content == content and not result.error


def test_real_not_found_and_unstructured_results_are_not_reinterpreted():
    call = ToolCall(id="read", name="get_order_details", arguments={"order_id": "#ABSENT"})
    result = extension_environment().get_response(call)
    assert result.error
    assert validate_read_response(call, result) is result
    call = ToolCall(id="find", name="find_user_id_by_email", arguments={"email": "aftersales@example.test"})
    result = extension_environment().get_response(call)
    assert result.content == "ext_user"
    assert validate_read_response(call, result) is result


def test_empty_order_observation_clears_cache_keeps_raw_and_allows_bounded_retry():
    probe = ScriptedProposer()
    session = Session(extension_environment(), task_id="extension:read_contract", proposer=probe, max_same_read=3)
    for name, arguments in [
        ("find_user_id_by_email", {"email": "aftersales@example.test"}),
        ("get_user_details", {"user_id": "ext_user"}),
        ("get_order_details", {"order_id": "#EXT001"}),
    ]:
        probe.next = action(name, **arguments)
        call = session.turn(U.text("My email is aftersales@example.test.")).tool_calls[0]
        result = session.execute(call)
        probe.next = A.text("Checked.")
        session.turn(result)
    assert "#EXT001" in session.state.orders
    probe.next = action("get_order_details", order_id="#EXT001")
    call = session.turn(U.text("Please check again.")).tool_calls[0]
    result = session.execute(call, fault="empty")
    row = session.executions[-1]
    assert result.error and row["transport_result"]["content"] == "null"
    assert row["response_validation"] == "INVALID_STRUCTURED_READ"
    probe.next = action("get_order_details", order_id="#EXT001")
    retry = session.turn(result).tool_calls[0]
    assert "#EXT001" not in session.state.orders
    assert "transport_result" not in str(session.model_calls[-1]["messages"])
    retried = session.execute(retry)
    assert not retried.error
    probe.next = action("get_order_details", order_id="#EXT001")
    call = session.turn(retried).tool_calls[0]
    final = session.execute(call)
    assert final.error and session.stop_reason == "REPEATED_READ_LIMIT"
    assert len(session.executions) == 6  # No implicit retry hidden inside the adapter.


def test_timeout_injection_keeps_underlying_exception_type_without_sensitive_details(monkeypatch):
    probe = ScriptedProposer()
    session = Session(extension_environment(), task_id="extension:read_exception_audit",
                      variant="baseline", proposer=probe)
    probe.next = action("get_order_details", order_id="#EXT001")
    call = session.turn(U.text("Check order #EXT001.")).tool_calls[0]
    calls = []
    sensitive_detail = "private connection credential must not be logged"

    def broken(candidate):
        calls.append(candidate.id)
        raise ConnectionError(sensitive_detail)

    monkeypatch.setattr(session.env, "get_response", broken)
    result = session.execute(call, fault="timeout_after")
    assert result.error and result.content == "Tool response timed out; execution outcome unknown"
    row = session.executions[-1]
    assert row["underlying_error_type"] == "ConnectionError"
    assert row["fault_applied"] and not row["executed"]
    assert sensitive_detail not in json.dumps(session.record())
    assert "ConnectionError" not in result.content
    assert calls == [call.id]  # No implicit retry after the exception or injected timeout.
