import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from tau2.data_model.message import UserMessage, ToolMessage
from agent.runtime import action

from agent.api_backend import DeepSeekProposer
from agent.local_backend import ModelProtocolError
from contracts.provenance import ROOT


def setup(text="Please confirm.", finish="stop"):
    config = json.loads((ROOT / "configs/aftersales_deepseek_smoke_v1.json").read_text())
    choice = NS(finish_reason=finish, message=NS(content=text, tool_calls=[]),
                model_dump=lambda: {"message": {"content": text}, "finish_reason": finish})
    response = NS(usage=NS(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 10}),
                  model="provider-model-version", id="test-response", choices=[choice])
    client = NS(chat=NS(completions=NS(create=Mock(return_value=response))))
    return DeepSeekProposer(config, client=client), client, config


def invoke(backend):
    return backend(messages=[UserMessage.text("hello")], tools=[])


def test_api_budget_and_receipt_without_credentials():
    backend, client, _ = setup()
    reply = invoke(backend)
    assert reply.content == "Please confirm."
    assert backend.calls == 1
    assert backend.estimated_cost > 0
    assert backend.last_receipt["response"]["model"] == "provider-model-version"
    assert "api_key" not in str(backend.last_receipt)
    assert client.chat.completions.create.call_args.kwargs["extra_body"] == {"thinking": {"type": "disabled"}}


@pytest.mark.parametrize("budget", ["calls", "dollars", "bytes"])
def test_budget_blocks_before_request(budget):
    backend, client, config = setup()
    if budget == "calls":
        config["max_calls"] = 0
    elif budget == "dollars":
        config["budget_usd"] = 0
    else:
        config["max_request_bytes"] = 1
    with pytest.raises(RuntimeError):
        invoke(backend)
    client.chat.completions.create.assert_not_called()


def test_request_failure_is_sanitized_and_never_retried():
    backend, client, _ = setup()
    client.chat.completions.create.side_effect = RuntimeError("secret credential material")
    with pytest.raises(RuntimeError, match="no automatic retries") as exc:
        invoke(backend)
    assert "secret" not in str(exc.value)
    with pytest.raises(RuntimeError, match="billing unknown"):
        invoke(backend)
    assert client.chat.completions.create.call_count == 1


def test_length_limit_cannot_execute():
    backend, _, _ = setup(finish="length")
    with pytest.raises(ModelProtocolError):
        invoke(backend)


def test_missing_usage_stops_subsequent_calls():
    backend, client, _ = setup()
    client.chat.completions.create.return_value.usage = None
    with pytest.raises(ModelProtocolError):
        invoke(backend)
    assert backend.unknown_billing


def test_api_history_serializes_arguments_as_json_strings():
    backend, client, _ = setup()
    call = action("get_order_details", order_id="#EXT001")
    backend(messages=[call, ToolMessage(role="tool", id="proposal", content="{}")], tools=[])
    history = client.chat.completions.create.call_args.kwargs["messages"]
    args = history[0]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, str) and json.loads(args) == {"order_id": "#EXT001"}


def test_api_preserves_mixed_proposal_for_controller_audit():
    backend, client, _ = setup(text="Let me check.")
    client.chat.completions.create.return_value.choices[0].message.tool_calls = [
        NS(id="call1", function=NS(name="find_user_id_by_email", arguments='{"email":"a@example.test"}'))]
    reply = invoke(backend)
    assert reply.content == "Let me check." and reply.tool_calls[0].name == "find_user_id_by_email"
