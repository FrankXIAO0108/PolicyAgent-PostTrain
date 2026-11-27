"""Retail adapters receive tool schemas and history, never a DB/task/evaluator."""
from copy import deepcopy

from goalbench_next.contracts import Action, Decision


class PublicTool:
    """Non-executable schema facade for the legacy controller's parameter checks."""
    def __init__(self, schema):
        from pydantic import create_model
        self.name = schema["function"]["name"]
        self.openai_schema = deepcopy(schema)
        params = schema["function"]["parameters"]
        required = params.get("required", [])
        def annotation(prop):
            types = {"string": str, "integer": int, "number": float, "boolean": bool, "object": dict}
            if prop.get("type") == "array":
                return list[annotation(prop.get("items", {}))]
            return types.get(prop.get("type"), object)
        self.params = create_model("PublicParameters", **{k: (annotation(v), ... if k in required else v.get("default", None)) for k, v in params.get("properties", {}).items()})

    def __call__(self, *args, **kwargs):
        raise RuntimeError("Adapters cannot execute tools; the benchmark owns the executor")


def native(message):
    from tau2.data_model.message import UserMessage, ToolMessage, AssistantMessage, ToolCall
    if message["role"] == "user":
        return UserMessage.text(message["content"])
    if message["role"] == "tool":
        return ToolMessage(role="tool", id=message["tool_call_id"], content=message["content"], error=message.get("error", False))
    return AssistantMessage(role="assistant", content=message["content"] or None,
                            tool_calls=[ToolCall(**a) for a in message.get("actions", [])] or None)


class RetailRuleAdapter:
    name, version, inference_mode = "retail-rule", "retail-rule-adapter-v2", "SCRIPTED_ENGINEERING"

    def __init__(self):
        from goalbench.adapters import PublicRuleProposer
        self.backend = PublicRuleProposer()

    def step(self, observation):
        from tau2.data_model.message import SystemMessage
        tools = [PublicTool(t) for t in observation.tools]
        messages = [SystemMessage(role="system", content=observation.policy)] + [native(m) for m in observation.history]
        raw = self.backend(messages=messages, tools=tools)
        return Decision(text=raw.content or "", actions=[Action(c.name, c.arguments, c.id) for c in raw.tool_calls or []],
                        audit={"model_calls": [{"messages": [m.model_dump(mode="json") for m in messages], "output": raw.model_dump(mode="json"), "source": "SCRIPTED_ENGINEERING"}]})


class RetailControllerAdapter:
    """AftersalesAgent bridge. Session prechecks/readbacks are not silently inherited."""
    name, version, inference_mode = "retail-controller", "aftersales-controller-adapter-v2", "SCRIPTED_ENGINEERING"

    def __init__(self):
        from goalbench.adapters import PublicRuleProposer
        self.backend = PublicRuleProposer()
        self.engine = self.state = None
        self.cursor = 0
        self.calls = []

    def propose(self, **kwargs):
        raw = self.backend(**kwargs)
        self.calls.append({"messages": [m.model_dump(mode="json") for m in kwargs["messages"]], "output": raw.model_dump(mode="json"), "source": "SCRIPTED_ENGINEERING"})
        return raw

    def step(self, observation):
        if self.engine is None:
            from goalbench._vendor.agent.aftersales import AftersalesAgent
            self.engine = AftersalesAgent(tools=[PublicTool(t) for t in observation.tools], domain_policy=observation.policy,
                                         llm="public-rule-probe", llm_args={"temperature": 0}, proposer=self.propose)
            self.state = self.engine.get_init_state()
        incoming = [native(m) for m in observation.history[self.cursor:] if m["role"] != "assistant"]
        self.cursor = len(observation.history)
        if not incoming:
            raise ValueError("Controller requires a new public observation")
        for message in incoming[:-1]:
            self.engine._observe(message, self.state)
        previous, events = len(self.calls), len(self.state.events)
        raw, self.state = self.engine.generate_next_message(incoming[-1], self.state)
        return Decision(text=raw.content or "", actions=[Action(c.name, c.arguments, c.id) for c in raw.tool_calls or []],
                        audit={"model_calls": deepcopy(self.calls[previous:]), "controller_events": deepcopy(self.state.events[events:])})
