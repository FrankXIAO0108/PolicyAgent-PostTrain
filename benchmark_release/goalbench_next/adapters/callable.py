"""Bridge any trusted in-process agent function to the public observation API."""
from goalbench_next.contracts import Decision, Action


class FunctionAdapter:
    version = "function-adapter-v1"
    inference_mode = "EXTERNAL_AGENT"

    def __init__(self, function, name="function-agent"):
        self.function, self.name = function, name

    def step(self, observation):
        value = self.function(observation)
        if isinstance(value, Decision):
            return value
        if not isinstance(value, dict):
            return value  # Kernel records a behavioral protocol failure.
        return Decision(text=value.get("text", ""), actions=[Action(**a) for a in value.get("actions", [])],
                        proposal=value.get("proposal"), finish=value.get("finish"), audit=value.get("audit", {}))
