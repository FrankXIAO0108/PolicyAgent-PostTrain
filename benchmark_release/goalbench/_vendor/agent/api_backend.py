"""Explicit-budget DeepSeek transport; credentials never enter records."""
import json
import math
import os

from tau2.data_model.message import AssistantMessage, ToolCall

from goalbench._vendor.agent.local_backend import chat_messages, EmptyModelResponse, ModelProtocolError


class APIBudgetExceeded(RuntimeError):
    """No provider request was sent because the declared budget cannot cover it."""


class DeepSeekProposer:
    def __init__(self, config, *, client=None, request_ledger=None):
        if config["api_base"] != "https://api.deepseek.com" or config["credential_env"] != "DEEPSEEK_API_KEY":
            raise ValueError("This transport is scoped to the official DeepSeek endpoint")
        self.config = config
        self.request_ledger = request_ledger
        self.ledger_task_key = None
        self.calls = 0
        self.estimated_cost = 0.0
        self.unknown_billing = False
        self.last_receipt = None
        self._sync()
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ[config["credential_env"]], base_url=config["api_base"],
                            timeout=config["timeout"], max_retries=0)
        self.client = client

    def _sync(self):
        if self.request_ledger is not None:
            snapshot = self.request_ledger.snapshot()
            self.calls = snapshot["calls"]
            self.estimated_cost = snapshot["conservative_cost_usd"]
            self.unknown_billing = snapshot["billing_unknown"]

    def __call__(self, **kwargs):
        self.last_receipt = None
        self._sync()
        try:
            return self._request(**kwargs)
        finally:
            self._sync()

    def _request(self, **kwargs):
        c = self.config
        if self.unknown_billing:
            raise RuntimeError("Previous request billing unknown")
        if self.calls >= c["max_calls"]:
            raise APIBudgetExceeded("API budget exhausted")
        body = {"model": c["model"], "messages": chat_messages(kwargs["messages"]),
                "tools": [t.openai_schema for t in kwargs["tools"]], "temperature": c["temperature"],
                "max_tokens": c["max_tokens"], "extra_body": {"thinking": {"type": "disabled"}}}
        # Transformers templates accept argument objects; the Chat Completions wire format requires strings.
        for message in body["messages"]:
            for call in message.get("tool_calls", []):
                call["function"]["arguments"] = json.dumps(call["function"]["arguments"], ensure_ascii=False)
        size = len(json.dumps(body, ensure_ascii=False).encode())
        if size > c["max_request_bytes"]:
            raise RuntimeError("API request byte budget exceeded")
        reserve = ((size + 4096) * c["conservative_input_usd_per_million"] +
                   c["max_tokens"] * c["conservative_output_usd_per_million"]) / 1_000_000
        if self.estimated_cost + reserve > c["budget_usd"]:
            raise APIBudgetExceeded("API conservative cost budget would be exceeded")
        request_id = None
        if self.request_ledger is not None:
            # begin commits PENDING before returning. A rejection here must never reach the network or fail().
            request_id = self.request_ledger.begin(body, reserve_usd=reserve, task_key=self.ledger_task_key)
            self._sync()
        else:
            self.calls += 1
        self.last_receipt = {"backend": "deepseek_api", "request": body, "call_number": self.calls}
        if request_id is not None:
            self.last_receipt["durable_request_id"] = request_id
        try:
            result = self.client.chat.completions.create(**body)
        except Exception as exc:
            self.unknown_billing = True
            self.last_receipt["error_type"] = type(exc).__name__
            if request_id is not None:
                self.request_ledger.fail(request_id, error_type=type(exc).__name__)
            raise RuntimeError("API request failed; no automatic retries") from None

        try:
            usage = result.usage.model_dump() if result.usage else None
            self.last_receipt["response"] = {"model": getattr(result, "model", None), "id": getattr(result, "id", None), "usage": usage}
            cost = self._usage_cost(usage)
        except Exception as exc:
            self.unknown_billing = True
            self.last_receipt["error_type"] = type(exc).__name__
            if request_id is not None:
                self.request_ledger.fail(request_id, error_type=type(exc).__name__)
            raise ModelProtocolError("Missing or invalid billing usage; stop further API calls") from None

        # Capture the raw choices without parsing tool arguments. Malformed output cannot erase known billing.
        capture_error = None
        try:
            choices = [choice.model_dump() for choice in result.choices]
            json.dumps(choices, allow_nan=False)
        except Exception as exc:
            choices, capture_error = None, type(exc).__name__
            self.last_receipt["response"]["choices_capture_error_type"] = capture_error
        self.last_receipt["response"]["choices"] = choices
        if request_id is not None:
            self.last_receipt["conservative_cost_usd"] = cost
            self.request_ledger.settle(request_id, self.last_receipt, cost_usd=cost)
        else:
            self.estimated_cost += cost
            self.last_receipt["conservative_cost_usd"] = cost
        # From here onward any error is a model-output/protocol error, not an unknown bill.
        if capture_error or not result.choices:
            raise ModelProtocolError("Malformed API choices")
        choice = result.choices[0]
        if choice.finish_reason not in {"stop", "tool_calls"}:
            raise ModelProtocolError("Incomplete API completion")
        m = choice.message
        calls = m.tool_calls or []
        if calls:
            proposals = []
            for call in calls:
                args = json.loads(call.function.arguments)
                if not isinstance(args, dict):
                    raise ModelProtocolError("Tool arguments must be an object")
                proposals.append(ToolCall(id=call.id, name=call.function.name, arguments=args))
            # Preserve the original proposal. The controller, not the transport, owns business protocol checks.
            return AssistantMessage(role="assistant", content=m.content, usage=usage, tool_calls=proposals)
        if not (m.content or "").strip():
            raise EmptyModelResponse("Empty API response")
        return AssistantMessage.text(m.content, usage=usage)

    def _usage_cost(self, usage):
        if not isinstance(usage, dict):
            raise ModelProtocolError("Missing billing usage")
        json.dumps(usage, allow_nan=False)
        for field in ("prompt_tokens", "completion_tokens"):
            if type(usage.get(field)) is not int or usage[field] < 0:
                raise ModelProtocolError("Invalid billing token count")
        if "total_tokens" in usage and (type(usage["total_tokens"]) is not int or usage["total_tokens"] < 0):
            raise ModelProtocolError("Invalid total token count")
        cost = (usage["prompt_tokens"] * self.config["conservative_input_usd_per_million"] +
                usage["completion_tokens"] * self.config["conservative_output_usd_per_million"]) / 1_000_000
        if not math.isfinite(cost) or cost < 0:
            raise ModelProtocolError("Invalid estimated billing cost")
        return cost
