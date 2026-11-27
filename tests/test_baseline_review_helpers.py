"""Regression coverage for historical dossier/review input formats."""
import json

import pytest

from src import _baseline_review as review


@pytest.mark.parametrize("payload", [{}, {"simulations": None}, {"simulations": []}])
def test_missing_simulation_is_rejected(payload):
    with pytest.raises(ValueError, match="No simulations found"):
        review.get_first_simulation(payload)


def test_only_first_simulation_is_selected():
    first = {"messages": []}
    assert review.get_first_simulation({"simulations": [first, {}]}) is first
    with pytest.raises(TypeError, match="Simulation is not a dict"):
        review.get_first_simulation({"simulations": [None, first]})


@pytest.mark.parametrize("extract,keys", [
    (review.extract_primary_content, ("content", "text", "message")),
    (review.extract_tool_result, ("tool_result", "result", "observation")),
])
def test_message_aliases_preserve_priority_and_structured_values(extract, keys):
    value = [{"amount": 0, "message": "退款"}]
    assert extract({keys[0]: [], keys[1]: value, keys[2]: "later"}) is value
    assert extract({keys[0]: 0, keys[1]: "later"}) == 0
    assert extract({keys[0]: {}, keys[1]: "", keys[2]: None}) is None


def test_tool_call_aliases_combine_in_order_without_deduplication():
    first = {"name": "get_order_details", "arguments": {"order_id": "#1"}}
    second = {"name": "calculate", "arguments": {"expression": "1+1"}}
    raw = {"tool_calls": [first], "tool_call": second, "function_call": [first]}
    assert review.extract_tool_calls(raw) == [first, second, first]
    assert review.extract_tool_calls({"tool_calls": None, "tool_call": []}) == []


def test_json_reader_preserves_unicode_and_rejects_malformed_input(tmp_path):
    path = tmp_path / "result.json"
    value = {"simulations": [{"messages": [{"content": "退款已申请"}]}]}
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    assert review.load_json(path) == value
    path.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        review.load_json(path)
