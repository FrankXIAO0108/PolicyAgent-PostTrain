"""Explicit checkpoint dialogue compatibility; never a Retail business tool."""
from copy import deepcopy
from dataclasses import dataclass

from tau2.data_model.message import ToolCall, ToolMessage

from agent.local_backend import EmptyModelResponse, ModelProtocolError, chat_messages
from contracts.model import interaction_protocol


PROTOCOL = "trl_respond_to_user_v1"
INSTRUCTION = (
    "\n<interaction_protocol name=\"trl_respond_to_user_v1\">\n"
    "Send every customer-facing message through respond_to_user(message), with no accompanying text. "
    "The next customer utterance is returned as that call's tool result. The initial request remains a user message. "
    "Retail writes remain proposals: the host controller validates them, obtains a fresh exact confirmation, "
    "and executes them. Prior host confirmation questions and receipts may appear as dialogue-tool calls in this "
    "history view; they are context, not evidence that a new write has executed. "
    "Do not repeat host confirmation UI. The host ends the session when the customer stops.\n"
    "</interaction_protocol>"
)


@dataclass(frozen=True)
class _DialogueTool:
    name: str = "respond_to_user"

    @property
    def openai_schema(self):
        return {"type": "function", "function": {
            "name": self.name, "description": "Send a customer-facing message and receive the next customer utterance.",
            "parameters": {"type": "object", "properties": {"message": {"type": "string"}},
                           "required": ["message"], "additionalProperties": False}}}


def render_history(messages):
    """Project a native history prefix; never mutate Session messages or invent stop replies."""
    rendered, mapping = [], []
    seen_user = False
    index = 0
    business_ids = {call.id for message in messages for call in getattr(message, "tool_calls", None) or []}
    while index < len(messages):
        current = messages[index]
        if getattr(current, "is_audio", False):
            raise ModelProtocolError("Checkpoint protocol supports text only")
        if current.role == "system" and not seen_user:
            rendered.append(current.model_copy(deep=True, update={"content": (current.content or "") + INSTRUCTION}))
            index += 1
            continue
        if current.role == "user" and not seen_user:
            if not rendered or rendered[0].role != "system":
                raise ModelProtocolError("An explicit runtime system prompt is required")
            seen_user = True
            rendered.append(current.model_copy(deep=True))
            index += 1
            continue
        if current.role != "assistant" or index + 1 >= len(messages):
            raise ModelProtocolError("Unpaired native conversation history")
        following = messages[index + 1]
        calls = current.tool_calls or []
        if calls:
            if (len(calls) != 1 or calls[0].name == "respond_to_user" or following.role != "tool"
                    or following.id != calls[0].id):
                raise ModelProtocolError("Invalid native business call/result history")
            rendered.extend([current.model_copy(deep=True), following.model_copy(deep=True)])
        else:
            if following.role != "user" or not (current.content or "").strip():
                raise ModelProtocolError("Dialogue text requires its actual user reply")
            identifier = f"protocol-dialogue-{index}"
            if identifier in business_ids:
                raise ModelProtocolError("Dialogue projection call ID collides with a business call")
            call = ToolCall(id=identifier, name="respond_to_user", arguments={"message": current.content})
            rendered.append(current.model_copy(deep=True, update={"content": None, "tool_calls": [call]}))
            rendered.append(ToolMessage(role="tool", id=identifier, name="respond_to_user",
                                        content=following.content or "", timestamp=following.timestamp))
            mapping.append({"assistant_message_index": index, "user_message_index": index + 1,
                            "synthetic_call_id": identifier, "origin": "RUNTIME_HISTORY_PROJECTION"})
        index += 2
    if not seen_user:
        raise ModelProtocolError("Initial user message is missing")
    return rendered, mapping


class CheckpointProtocolAdapter:
    input_protocol = PROTOCOL

    def __init__(self, backend, *, interaction_protocol):
        if interaction_protocol != PROTOCOL:
            raise ValueError("Explicit trl_respond_to_user_v1 protocol is required")
        self.backend = backend
        self.last_receipt = None

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def __call__(self, **kwargs):
        self.last_receipt = {"backend": "checkpoint_protocol_adapter", "input_protocol": PROTOCOL,
                             "adapter_version": "checkpoint-protocol-adapter-v1",
                             "historical_training_prompt_reproduced": False,
                             "native_request": {"messages": [m.model_dump(mode="json", exclude={"raw_data"}) for m in kwargs["messages"]],
                                                "tools": [t.openai_schema for t in kwargs["tools"]]}}
        called = False
        try:
            if any(tool.name == "respond_to_user" for tool in kwargs["tools"]):
                raise ModelProtocolError("respond_to_user must not be registered as a business tool")
            messages, mapping = render_history(kwargs["messages"])
            tools = [*kwargs["tools"], _DialogueTool()]
            self.last_receipt.update(model_input={"messages": chat_messages(messages), "tools": [t.openai_schema for t in tools]},
                                     history_mapping=mapping)
            called = True
            original = self.backend(**(kwargs | {"messages": messages, "tools": tools}))
            self.last_receipt["raw_model_output"] = original.model_dump(mode="json", exclude={"raw_data"})
            calls = original.tool_calls or []
            dialogue = [call for call in calls if call.name == "respond_to_user"]
            if dialogue:
                args = dialogue[0].arguments
                if (len(calls) != 1 or (original.content or "").strip() or set(args) != {"message"}
                        or not isinstance(args["message"], str) or not args["message"].strip()):
                    raise ModelProtocolError("Malformed respond_to_user output")
                normalized = original.model_copy(deep=True, update={"content": args["message"], "tool_calls": None, "raw_data": None})
                self.last_receipt["output_conversion"] = "DIALOGUE_TOOL_TO_NATIVE_TEXT"
            elif calls:
                normalized = original.model_copy(deep=True, update={"raw_data": None})
                self.last_receipt["output_conversion"] = "BUSINESS_PROPOSAL_UNCHANGED"
            else:
                if not (original.content or "").strip():
                    raise EmptyModelResponse("Empty completed checkpoint turn")
                raise ModelProtocolError("This protocol requires respond_to_user while the native session is open")
            self.last_receipt["normalized_output"] = normalized.model_dump(mode="json", exclude={"raw_data"})
            return normalized
        except Exception as exc:
            self.last_receipt["error_type"] = type(exc).__name__
            raise
        finally:
            receipt = getattr(self.backend, "last_receipt", None) if called else None
            if receipt is not None:
                self.last_receipt["provider_receipt"] = deepcopy(receipt)
                if "response" in receipt:
                    self.last_receipt["response"] = deepcopy(receipt["response"])


def adapt_checkpoint_backend(backend, config):
    protocol = interaction_protocol(config)
    return CheckpointProtocolAdapter(backend, interaction_protocol=protocol) if protocol == PROTOCOL else backend


class EndpointCheckpointProposer:
    """Receipt-preserving access to the existing tau2 endpoint transport."""
    def __init__(self, generate_fn=None):
        self.generate_fn = generate_fn
        self.last_receipt = None

    def __call__(self, **kwargs):
        from tau2.utils.llm_utils import generate, to_litellm_messages
        self.last_receipt = {"backend": "tau2_checkpoint_endpoint", "request_capture": "TAU2_GENERATE_INPUT",
                             "request": {"model": kwargs["model"], "messages": to_litellm_messages(kwargs["messages"]),
                                         "tools": [tool.openai_schema for tool in kwargs["tools"]],
                                         "parameters": {k: kwargs[k] for k in ("api_base", "temperature", "seed", "max_tokens", "timeout") if k in kwargs}}}
        try:
            result = (self.generate_fn or generate)(**kwargs)
            raw = result.raw_data or {}
            # Provider choices/usage are evidence; arbitrary SDK metadata and credentials are not.
            self.last_receipt["response"] = {k: deepcopy(raw[k]) for k in ("id", "model", "usage", "choices") if k in raw}
            choices = raw.get("choices") or []
            if not choices or choices[0].get("finish_reason") not in {"stop", "tool_calls"}:
                raise ModelProtocolError("Endpoint completion receipt is missing or incomplete")
            return result.model_copy(deep=True, update={"raw_data": None})
        except Exception as exc:
            self.last_receipt["error_type"] = type(exc).__name__
            raise
