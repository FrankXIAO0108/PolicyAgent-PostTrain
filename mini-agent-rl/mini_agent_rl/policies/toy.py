"""The only learned decision is correct vs incorrect submission.

Lookup/add are scripted with probability 1. A Bernoulli logit controls the
terminal action. This is a real scalar policy, not a neural language model.
"""
import json
import math
import random

from ..contracts import Decision, PolicySnapshot, StepResult, canonical

LOOKUP, ADD, CORRECT, INCORRECT = 1, 2, 3, 4


def probability(logit: float) -> float:
    if not math.isfinite(logit):
        raise ValueError("Nonfinite policy parameter")
    return 1.0 / (1.0 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1.0 + math.exp(logit))


def logprob(token: int, logit: float) -> float:
    softplus = max(logit, 0.0) + math.log1p(math.exp(-abs(logit)))
    return logit - softplus if token == CORRECT else -softplus if token == INCORRECT else 0.0


class ToyPolicy:
    def __init__(self, snapshot: PolicySnapshot):
        if snapshot.backend != "toy_scalar":
            raise ValueError("ToyPolicy requires toy_scalar weights")
        self.snapshot = snapshot
        self.logit = snapshot.state()["logit"]

    def act(self, observation: StepResult, rng: random.Random) -> Decision:
        data = json.loads(observation.observation_json)
        if data["stage"] == "lookup":
            return Decision("lookup", "{}", (LOOKUP,), (0.0,))
        if data["stage"] == "add":
            return Decision("add", canonical({"a": data["a"], "b": data["b"]}), (ADD,), (0.0,))
        if data["stage"] != "submit":
            raise ValueError("Unknown observation stage")
        correct = rng.random() < probability(self.logit)
        token = CORRECT if correct else INCORRECT
        return Decision("submit", canonical({"answer": data["answer"] + (not correct)}),
                        (token,), (logprob(token, self.logit),))

