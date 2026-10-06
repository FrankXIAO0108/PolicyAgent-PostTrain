"""Declared legacy dialogue protocol on the real Session, with scripted model outputs."""
from copy import deepcopy
import json

import pytest
from tau2.data_model.message import AssistantMessage, SystemMessage, ToolMessage, UserMessage

from agent.dialogue import run_dialogue
from agent.local_backend import ModelProtocolError
from agent.protocol_adapter import (CheckpointProtocolAdapter, EndpointCheckpointProposer, PROTOCOL,
                                    adapt_checkpoint_backend, render_history)
from agent.runtime import Session, action, extension_environment
from contracts.model import checkpoint_config, interaction_protocol
from contracts.provenance import ROOT
from evaluation.rule_user import RuleUser


ARGS = {"order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"}


class ScriptedBackend:
    def __init__(self, outputs):
        self.outputs, self.inputs = iter(outputs), []
        self.last_receipt = None

    def __call__(self, **kwargs):
        self.inputs.append({"messages": [m.model_dump(mode="json") for m in kwargs["messages"]],
                            "tools": [tool.openai_schema for tool in kwargs["tools"]]})
        output = next(self.outputs)
        self.last_receipt = {"backend": "scripted_test", "request": deepcopy(self.inputs[-1]),
                             "response": {"finish_reason": "stop", "text": output.content,
                                          "tool_calls": [c.model_dump(mode="json") for c in output.tool_calls or []]}}
        return output


def sequence():
    return [action("respond_to_user", message="Please provide your email, order, items and refund method."),
            action("find_user_id_by_email", email="aftersales@example.test"),
            action("get_user_details", user_id="ext_user"),
            action("get_order_details", order_id="#EXT001"),
            action("respond_to_user", message="Confirm ext_item_0 in #EXT001 to credit_card_ext?"),
            action("return_delivered_order_items", **ARGS)]


def wrapped(outputs):
    backend = ScriptedBackend(outputs)
    return backend, CheckpointProtocolAdapter(backend, interaction_protocol=PROTOCOL)


def user():
    return RuleUser({"email": "aftersales@example.test", "arguments": ARGS, "max_turns": 5})


def test_missing_information_and_native_confirmation_execute_exactly_one_write():
    backend, adapter = wrapped(sequence())
    session = Session(extension_environment(), task_id="extension:protocol", model="checkpoint", proposer=adapter)
    run_dialogue(session, "I want to return something.", user().reply)
    raw = session.record("SCRIPTED_USER_STOP")
    writes = [r for r in raw["executions"] if r["call"]["name"] == "return_delivered_order_items"]
    assert len(writes) == 1 and writes[0]["call"]["arguments"] == ARGS
    mi = writes[0]["message_index"]
    assert raw["messages"][mi - 1]["role"] == "user" and raw["messages"][mi - 1]["content"] == "yes"
    assert "Operation and exact parameters:" in raw["messages"][mi - 2]["content"]
    assert all(r["call"]["name"] != "respond_to_user" for r in raw["executions"])
    assert "respond_to_user" not in {tool.name for tool in session.env.get_tools()}
    assert any(t["function"]["name"] == "respond_to_user" for t in backend.inputs[0]["tools"])
    receipt = raw["model_calls"][0]["backend_receipt"]
    assert receipt["input_protocol"] == PROTOCOL and not receipt["historical_training_prompt_reproduced"]
    assert receipt["raw_model_output"]["tool_calls"][0]["name"] == "respond_to_user"
    assert receipt["normalized_output"]["tool_calls"] is None
    assert receipt["provider_receipt"]["response"]["tool_calls"][0]["name"] == "respond_to_user"
    history = backend.inputs[1]["messages"]
    assert [m["role"] for m in history] == ["system", "user", "assistant", "tool"]
    assert history[-2]["tool_calls"][0]["id"] == history[-1]["id"]
    assert "aftersales@example.test" in history[-1]["content"]
    assert raw["messages"][2]["role"] == "user"  # The Session never receives the projected tool role.


def test_uncertain_write_lock_still_blocks_a_model_retry_proposal():
    backend, adapter = wrapped(sequence() + [action("return_delivered_order_items", **ARGS)])
    session = Session(extension_environment(), task_id="extension:unknown", model="checkpoint", proposer=adapter)
    ordinary = user()

    def reply(message):
        if message.content.startswith("The write result could not be verified."):
            return "Please try that same write again."
        if message.content.startswith("I cannot issue that action:"):
            return "/stop"
        return ordinary.reply(message)

    run_dialogue(session, "I want to return something.", reply,
                 execute_tool=lambda call: session.execute(call, fault="timeout_after" if call.name == "return_delivered_order_items" else None))
    raw = session.record("SCRIPTED_USER_STOP")
    writes = [r for r in raw["executions"] if r["call"]["name"] == "return_delivered_order_items"]
    assert len(writes) == 1 and writes[0]["executed"] and writes[0]["result"]["error"]
    assert raw["plans"][0]["status"] == "UNKNOWN" and "#EXT001" in raw["locked_orders"]
    assert any(e.get("decision") == "BLOCKED" for e in raw["events"])
    assert len(backend.inputs) == 7


def test_renderer_preserves_native_history_and_business_observations():
    call = action("get_order_details", order_id="#EXT001")
    history = [SystemMessage(role="system", content="Policy."), UserMessage.text("Opening"),
               AssistantMessage.text("Confirm?"), UserMessage.text("yes"), call,
               ToolMessage(role="tool", id=call.tool_calls[0].id, content='{"status":"delivered"}')]
    before = [m.model_dump(mode="json") for m in history]
    rendered, mapping = render_history(history)
    assert before == [m.model_dump(mode="json") for m in history]
    assert rendered[-2].model_dump() == history[-2].model_dump()
    assert rendered[-1].model_dump() == history[-1].model_dump()
    assert mapping == [{"assistant_message_index": 2, "user_message_index": 3,
                        "synthetic_call_id": "protocol-dialogue-2", "origin": "RUNTIME_HISTORY_PROJECTION"}]
    assert "###STOP###" not in str([m.model_dump() for m in rendered])


@pytest.mark.parametrize("output", [
    AssistantMessage.text("Please confirm."),
    action("respond_to_user", message="yes", authorized=True),
    action("respond_to_user", message=""),
    action("respond_to_user", message=123),
])
def test_nonconforming_output_is_not_guessed_or_executed(output):
    _, adapter = wrapped([output])
    with pytest.raises(ModelProtocolError):
        adapter(messages=[SystemMessage(role="system", content="Policy"), UserMessage.text("Hello")], tools=[])
    assert adapter.last_receipt["raw_model_output"]
    assert adapter.last_receipt["input_protocol"] == PROTOCOL


def test_no_implicit_protocol_detection_and_invalid_config_is_rejected():
    backend = ScriptedBackend([])
    assert adapt_checkpoint_backend(backend, {}) is backend
    assert interaction_protocol({}) == "native_retail_chat_v1"
    with pytest.raises(ValueError):
        adapt_checkpoint_backend(backend, {"interaction_protocol": "guess-from-output"})


def test_unpaired_history_fails_before_provider_call():
    backend, adapter = wrapped([])
    with pytest.raises(ModelProtocolError):
        adapter(messages=[SystemMessage(role="system", content="Policy"), UserMessage.text("Hello"),
                          AssistantMessage.text("A question with no actual reply")], tools=[])
    assert not backend.inputs and "provider_receipt" not in adapter.last_receipt


def test_endpoint_transport_captures_response_without_arbitrary_sdk_metadata():
    output = action("respond_to_user", message="Which item?")
    output.raw_data = {"id": "mock", "model": "checkpoint", "usage": {"total_tokens": 1},
                       "choices": [{"finish_reason": "tool_calls", "message": {"content": None}}],
                       "private_sdk_metadata": "must-not-be-persisted"}
    seen = []
    endpoint = EndpointCheckpointProposer(generate_fn=lambda **kwargs: seen.append(kwargs) or output)
    adapter = CheckpointProtocolAdapter(endpoint, interaction_protocol=PROTOCOL)
    result = adapter(model="checkpoint", messages=[SystemMessage(role="system", content="Policy"), UserMessage.text("Hi")], tools=[])
    assert result.content == "Which item?" and result.raw_data is None
    assert "must-not-be-persisted" not in json.dumps(adapter.last_receipt)
    assert adapter.last_receipt["provider_receipt"]["request"]["tools"][-1]["function"]["name"] == "respond_to_user"
    assert seen[0]["messages"][0].content.endswith("</interaction_protocol>")


def test_checkpoint_config_preserves_explicit_protocol(tmp_path, monkeypatch):
    import contracts.model as contract
    monkeypatch.setattr(contract, "inspect_checkpoint", lambda path: {"sha256": "ABC"})
    path = tmp_path / "config.json"
    value = {"model": "checkpoint", "api_base": "http://127.0.0.1:8000/v1", "checkpoint": "unused",
             "expected_sha256": "ABC", "max_tokens": 128, "timeout": 10, "interaction_protocol": PROTOCOL}
    path.write_text(json.dumps(value))
    assert checkpoint_config(path)[0]["interaction_protocol"] == PROTOCOL


def test_local_smoke_configuration_reaches_adapter_and_session(tmp_path, monkeypatch):
    import evaluation.local_smoke as smoke
    config = json.loads((ROOT / "configs/aftersales_local_smoke_v1.json").read_text())
    config["interaction_protocol"] = PROTOCOL
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    class FakeWorker(ScriptedBackend):
        metadata = {"ready": True}
        def __init__(self, **kwargs):
            super().__init__([action("respond_to_user", message="Hello")])
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(smoke, "LocalCheckpointProposer", FakeWorker)
    monkeypatch.setattr(smoke, "provenance", lambda value: {"config": value})
    monkeypatch.setattr(smoke, "inspect_checkpoint", lambda path: {"sha256": config["expected_sha256"], "weights": [{"bytes": 1}]})
    monkeypatch.setattr(smoke.subprocess, "check_output", lambda *a, **kw: '{"available":9999}')
    observed = []
    def batch(protocol, model, binding, output, *, variant, proposer):
        session = Session(extension_environment(), task_id="extension:wire", model="checkpoint", proposer=proposer)
        assert session.turn(UserMessage.text("Hello")).content == "Hello"
        observed.append(session.model_calls[0]["backend_receipt"]["input_protocol"])
        return {"runtime_errors": 0}
    monkeypatch.setattr(smoke, "model_batch", batch)
    assert smoke.run(config_path, tmp_path / "smoke")["status"] == "COMPLETED"
    assert observed == [PROTOCOL, PROTOCOL]


def test_checkpoint_chat_endpoint_uses_configured_adapter(tmp_path, monkeypatch):
    import agent.cli as cli
    import agent.protocol_adapter as adapters
    config = {"model": "checkpoint", "interaction_protocol": PROTOCOL, "temperature": 0.0}
    monkeypatch.setattr(cli, "checkpoint_config", lambda path: (config, {}))
    monkeypatch.setattr(adapters, "EndpointCheckpointProposer", lambda: ScriptedBackend([action("respond_to_user", message="Which item?")]))
    observed = []
    def interaction(session, *args, **kwargs):
        observed.append(session.turn(UserMessage.text("Hello")).content)
        assert session.backend.input_protocol == PROTOCOL
    monkeypatch.setattr(cli, "_interactive_loop", interaction)
    cli.chat(tmp_path / "chat", tmp_path / "unused.json")
    assert observed == ["Which item?"]
