"""Adapter boundaries. Real LLM/Retail implementations are future work."""
import random
from typing import Protocol

from .contracts import Decision, PolicySnapshot, RolloutGroup, StepResult, Task


class Environment(Protocol):
    def reset(self, task: Task) -> StepResult: ...
    def step(self, decision: Decision) -> StepResult: ...
    def close(self) -> None: ...


class Policy(Protocol):
    snapshot: PolicySnapshot
    def act(self, observation: StepResult, rng: random.Random) -> Decision: ...


class Learner(Protocol):
    snapshot: PolicySnapshot
    def update(self, group: RolloutGroup) -> dict: ...
    def state_dict(self) -> dict: ...

