"""Format-only regressions. No business tools, model weights or APIs."""
import json
from types import SimpleNamespace

import pytest

from contracts.tool_output import tool_payload
from src.training.rollout_diagnostics import GuardedTrajectoryTrace


def envelope(arguments, name="respond_to_user"):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


@pytest.mark.parametrize("message", [
    'Status is "processed", not "delivered".',
    'Literal </tool_call> and <think> must be preserved.',
    "中文与 English\nC:\\orders\\file", "emoji \U0001f642 and tab\t",
])
def test_valid_string_values_are_preserved(message):
    assert tool_payload(envelope({"message": message}))["arguments"]["message"] == message


@pytest.mark.parametrize("payload", [
    '{"name":"respond_to_user","arguments":{"message":"status is "processed""}}',
    '{"name":"respond_to_user","arguments":{"message":"confirm?"}',
    '{"name":"x","name":"y","arguments":{}}',
    '{"name":"x","arguments":{"amount":NaN}}',
    '{"name":"x","arguments":{"amount":Infinity}}',
    '{"name":"x","arguments":{"amount":1e999}}',
    '{"name":"x","arguments":{"order_id":"A","order_id":"B"}}',
    '[{"name":"x","arguments":{}}]',
    '{"name":"x","arguments":{},"extra":1}',
    '{"name":"x","arguments":"{}"}',
])
def test_invalid_json_or_schema_is_never_repaired(payload):
    with pytest.raises(ValueError):
        tool_payload("<tool_call>" + payload + "</tool_call>")


@pytest.mark.parametrize("mutate", [lambda s: s+s, lambda s: s+"Done", lambda s: "Done"+s,
                                       lambda s: s[:-12]])
def test_envelope_is_single_and_complete(mutate):
    with pytest.raises(ValueError):
        tool_payload(mutate(envelope({"message": "confirm"})))


def trace_report(content):
    trace = GuardedTrajectoryTrace(100, 200, lambda event: None)
    trace.generated(trace.start([[1, 2]]), [[1, 2]], [[10, 99]], 99)
    return trace.summarize(([[1, 2]], [[10, 99]], [[1, 1]],
                           [[{"role": "assistant", "content": content}]]),
                          [SimpleNamespace(_runtime_stop_signals=[], _user_stopped=False)],
                          SimpleNamespace(eos_token_id=99), 10)[0]


@pytest.mark.parametrize("text", [
    '<tool_call>{"name":"respond_to_user","arguments":{"message":"confirm?"}</tool_call>',
    '<tool_call>{"name":"respond_to_user","arguments":{"message":""bad""}}</tool_call>',
    '  <tool_call', '</tool_call>', '<think>reason</think> <tool_call>bad',
])
def test_guarded_trace_diagnoses_unparsed_calls_without_changing_reward_eligibility(text):
    report = trace_report(text)
    assert report["stop_reason"] == "PARSE_OR_PROTOCOL_ERROR"
    assert "PARSE_OR_PROTOCOL_ERROR" in report["stop_flags"]
    assert not report["unresolved_tool_call"]
    assert not report["model_completion_truncated"]
    assert not report["framework_loop_abnormal_end"]


def test_ordinary_eos_and_quoted_tag_explanation_are_not_protocol_failure():
    for text in ['Please confirm.', 'The literal "<tool_call>" is a tag.']:
        assert trace_report(text)["stop_reason"] == "MODEL_EOS_BEFORE_USER_STOP"


@pytest.fixture
def schema():
    from agent.format_constraints import tool_schema
    return tool_schema([{"type": "function", "function": {
        "name": "respond_to_user", "parameters": {"type": "object", "properties": {
            "message": {"type": "string"}}, "required": ["message"], "additionalProperties": False}}},
        {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object",
            "properties": {"order_id": {"type": "string"}}, "required": ["order_id"], "additionalProperties": False}}}])


def allowed(text, schema):
    from agent.format_constraints import character_parser
    parser = character_parser(schema)
    for char in text:
        if char not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(char)
    return parser.can_end()


@pytest.mark.parametrize("args,name", [
    ({"message": 'Status is "processed".\nQuote \\ and </tool_call>.'}, "respond_to_user"),
    ({"order_id": "#W5362037"}, "lookup"),
])
def test_constraint_accepts_and_preserves_valid_calls(schema, args, name):
    pytest.importorskip("lmformatenforcer")
    from agent.format_constraints import validate_completion
    text = envelope(args, name)
    assert allowed(text, schema)
    assert validate_completion(text, schema)["arguments"] == args


@pytest.mark.parametrize("text", [
    '<tool_call>\n{"name":"respond_to_user","arguments":{"message":"status is "processed""}}\n</tool_call>',
    '<tool_call>\n{"name":"respond_to_user","arguments":{"message":"confirm?"}\n</tool_call>',
    envelope({"message": 12}), envelope({"message": "hello"}, "invented_tool"),
    envelope({"order_id": 123}, "lookup"), envelope({"message": "hello"}) + "done",
])
def test_constraint_rejects_bad_format_schema_and_premature_end(schema, text):
    pytest.importorskip("lmformatenforcer")
    assert not allowed(text, schema)


def test_constrained_mode_requires_a_communication_tool():
    from agent.format_constraints import tool_schema
    with pytest.raises(ValueError, match="respond_to_user"):
        tool_schema([])
