"""Scope-limited check extraction: preserve legacy messages and lazy evaluation."""
from copy import deepcopy
from datetime import datetime
import json
from types import SimpleNamespace

from pydantic import BaseModel
import pytest
from tau2.data_model.message import ToolCall, ToolMessage

from agent.execution_checks import (
    after_tool_call, before_tool_call, check_current_order, check_issued_call,
)
from agent.tool_response import validate_read_response


@pytest.fixture(autouse=True)
def freeze_message_time(monkeypatch):
    """Compare complete ToolMessages without an accidental wall-clock race."""
    import tau2.utils.utils as utils

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 8, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(utils, "datetime", FixedDateTime)


class Params(BaseModel):
    order_id: str


def call(name="lookup", **arguments):
    return ToolCall(id="call-1", name=name, arguments=arguments or {"order_id": "#ORDER"})


def tool():
    return SimpleNamespace(name="lookup", params=Params)


def test_proposal_contract_success_is_only_one_check_and_does_not_mutate():
    proposal = call()
    before = deepcopy(proposal.model_dump())
    decision = before_tool_call(proposal, tools=[tool()], allowed_names={"lookup"})
    assert decision.passed is True
    assert decision.phase == "PROPOSE"
    assert decision.reason is None
    assert decision.to_dict()["scope"] == "SINGLE_CHECK_ONLY"
    assert "authorized" not in decision.to_dict()
    assert proposal.model_dump() == before


@pytest.mark.parametrize("arguments,reason", [
    ({"order_id": 123}, "Invalid tool parameters (ValidationError)"),
    ({}, "Invalid tool parameters (ValidationError)"),
    ({"order_id": "#ORDER", "authorized": True}, "Invalid tool parameters (WriteRejected)"),
    (None, "Invalid tool parameters (TypeError)"),
])
def test_parameter_failures_preserve_existing_exception_names(arguments, reason):
    proposal = SimpleNamespace(name="lookup", arguments=arguments)
    decision = before_tool_call(proposal, tools=[tool()], allowed_names={"lookup"})
    assert decision.passed is False
    assert decision.reason == reason


def test_unsupported_name_precedes_any_argument_access():
    class Unsupported:
        name = "missing"

        @property
        def arguments(self):
            raise AssertionError("An unsupported tool must not evaluate arguments")

    decision = before_tool_call(Unsupported(), tools=[tool()], allowed_names={"lookup"})
    assert decision.reason == "Tool is not supported by this variant"
    assert not before_tool_call(call(), tools=[tool()], allowed_names=set()).passed


def test_invalid_tool_schema_still_propagates_configuration_error():
    with pytest.raises(AttributeError):
        before_tool_call(call(), tools=[SimpleNamespace(name="lookup", params=object())], allowed_names={"lookup"})


def test_canonical_rejection_is_preserved_without_normalizing_arguments():
    class Amount(BaseModel):
        value: float

    proposal = SimpleNamespace(name="price", arguments={"value": float("nan")})
    decision = before_tool_call(proposal, tools=[SimpleNamespace(name="price", params=Amount)], allowed_names={"price"})
    assert decision.reason == "Invalid tool parameters (ValueError)"


def test_issued_binding_preserves_none_and_mismatch_short_circuit():
    class NoIteration:
        def __iter__(self):
            raise AssertionError("Execution history must not be traversed")

    proposal = call()
    for issued in (None, call(order_id="OTHER")):
        decision = check_issued_call(proposal, issued, NoIteration())
        assert not decision.passed
        assert decision.reason == "Unbound, altered or already executed tool call"


def test_issued_binding_duplicate_is_blocked_but_malformed_history_still_raises():
    proposal = call()
    assert check_issued_call(proposal, proposal.model_copy(), []).passed
    duplicate = check_issued_call(proposal, proposal, [{"call": {"id": proposal.id}}])
    assert not duplicate.passed
    with pytest.raises(KeyError):
        check_issued_call(proposal, proposal, [{}])


def test_current_order_error_does_not_parse_preview_or_read_content():
    class FailedRead:
        error = True

        @property
        def content(self):
            raise AssertionError("A failed observation must short-circuit")

    result = check_current_order(FailedRead(), object())
    assert not result.passed
    assert result.reason == "Order changed after confirmation; write was not executed"


@pytest.mark.parametrize("content,preview,reason", [
    ('{"order_id":"OTHER"}', '{"before_order":{"order_id":"#ORDER"}}', "Order changed after confirmation; write was not executed"),
    ("invalid JSON", "{}", "Could not verify current order before execution"),
    ("{}", "invalid JSON", "Could not verify current order before execution"),
    (None, "{}", "Could not verify current order before execution"),
])
def test_current_order_failures_keep_existing_reason(content, preview, reason):
    decision = check_current_order(SimpleNamespace(error=False, content=content), preview)
    assert not decision.passed
    assert decision.reason == reason


def test_current_order_success_and_previously_uncaught_errors():
    result = check_current_order(SimpleNamespace(error=False, content='{"order_id":"#ORDER"}'),
                                 '{"before_order":{"order_id":"#ORDER"}}')
    assert result.passed and result.phase == "COMMIT"
    assert result.to_dict()["scope"] == "SINGLE_CHECK_ONLY"
    with pytest.raises(KeyError):
        check_current_order(SimpleNamespace(error=False, content="{}"), "{}")
    with pytest.raises(AttributeError):
        check_current_order(None, "{}")


@pytest.mark.parametrize("name,error", [("calculate", False), ("get_order_details", True)])
def test_untyped_or_error_response_preserves_identity_without_claiming_verification(name, error):
    proposal = call(name)
    result = ToolMessage(role="tool", id=proposal.id, content="unchanged", error=error)
    observation = after_tool_call(proposal, result)
    assert observation.result is result
    assert observation.verified is None
    assert "result" not in observation.to_dict()
    assert "unchanged" not in json.dumps(observation.to_dict())
    assert observation.to_dict()["scope"] == "SINGLE_CHECK_ONLY"


def test_invalid_structured_read_matches_original_validator_exactly():
    proposal = call("get_order_details")
    result = ToolMessage(role="tool", id=proposal.id, content="null")
    expected = validate_read_response(proposal, result)
    observation = after_tool_call(proposal, result)
    assert observation.result.model_dump() == expected.model_dump()
    assert observation.result is not result
    assert observation.verified is False
    assert result.content == "null" and result.error is False


def test_valid_structured_read_only_verifies_schema_and_entity():
    proposal = call("get_item_details", item_id="item-1")
    result = ToolMessage(role="tool", id=proposal.id,
                         content=json.dumps({"item_id": "item-1", "options": {}, "price": 1.0, "available": True}))
    observation = after_tool_call(proposal, result)
    assert observation.result is result
    assert observation.verified is True
    assert observation.check == "READ_RESPONSE_SCHEMA"


def test_matching_readback_keeps_original_result_identity():
    proposal = call("cancel_pending_order")
    result = ToolMessage(role="tool", id=proposal.id, content='{"status":"cancelled"}')
    readback = ToolMessage(role="tool", id="readback", content='{"status":"cancelled"}')
    observation = after_tool_call(proposal, result, readback=readback)
    assert observation.result is result
    assert observation.verified is True
    assert observation.check == "WRITE_READBACK_MATCH"


@pytest.mark.parametrize("content,error", [('{}', False), ('invalid', False), ('ignored', True)])
def test_readback_mismatch_uses_exact_legacy_error_message(content, error):
    proposal = call("cancel_pending_order")
    result = ToolMessage(role="tool", id=proposal.id, content='{"status":"cancelled"}')
    readback = ToolMessage(role="tool", id="readback", content=content, error=error)
    observation = after_tool_call(proposal, result, readback=readback)
    expected = ToolMessage(role="tool", id=proposal.id, name=proposal.name, error=True,
                           content="Write return and public read-back disagree; outcome unknown")
    assert observation.result.model_dump() == expected.model_dump()
    assert observation.verified is False
    assert result.error is False


def test_readback_error_short_circuits_original_result_content():
    class Unreadable:
        error = False

        @property
        def content(self):
            raise AssertionError("Readback error should not evaluate result JSON")

    observation = after_tool_call(call(), Unreadable(), readback=SimpleNamespace(error=True))
    assert observation.result.error is True


def test_explicit_none_readback_is_not_the_unset_sentinel():
    with pytest.raises(AttributeError):
        after_tool_call(call(), ToolMessage(role="tool", id="call-1", content="{}"), readback=None)


def test_existing_tool_error_never_becomes_verified_success():
    proposal = call("cancel_pending_order")
    result = ToolMessage(role="tool", id=proposal.id, content='{"status":"cancelled"}', error=True)
    observation = after_tool_call(proposal, result, readback=ToolMessage(role="tool", id="readback", content=result.content))
    assert observation.result is result
    assert observation.verified is None
