"""A three-tool deterministic environment: lookup -> add -> submit.

The token vocabulary is symbolic and synthetic, NOT an LLM tokenizer.
"""
import json
import random

from ..contracts import Decision, StepResult, Task, canonical


class InvalidToolAction(ValueError):
    """A model's invalid business action, distinct from runtime failures."""


class ArithmeticEnvironment:
    def reset(self, task: Task) -> StepResult:
        rng = random.Random(task.seed)
        self.a, self.b = rng.randrange(1, 10), rng.randrange(1, 10)
        self.stage, self.closed = "lookup", False
        self.answer = None
        return StepResult(canonical({"stage": self.stage}), (100,), False, None)

    def step(self, decision: Decision) -> StepResult:
        if self.closed or self.stage == "done":
            raise RuntimeError("Environment is closed or terminal")
        args = json.loads(decision.arguments_json)
        if self.stage == "lookup" and decision.tool == "lookup":
            self.stage = "add"
            return StepResult(canonical({"stage": "add", "a": self.a, "b": self.b}),
                              (101, 200 + self.a, 200 + self.b), False, None)
        if self.stage == "add" and decision.tool == "add" and args == {"a": self.a, "b": self.b}:
            self.answer, self.stage = self.a + self.b, "submit"
            return StepResult(canonical({"stage": "submit", "answer": self.answer}),
                              (102, 200 + self.answer), False, None)
        if self.stage == "submit" and decision.tool == "submit":
            reward = float(args.get("answer") == self.answer)
            self.stage = "done"
            return StepResult(canonical({"stage": "done"}), (103,), True, reward)
        raise InvalidToolAction("Invalid scripted tool protocol")

    def close(self) -> None:
        self.closed = True

