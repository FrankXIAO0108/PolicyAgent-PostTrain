"""Public JSON boundary. No environment, task, goal or evaluator in observations."""
from dataclasses import dataclass, field, asdict
from typing import Any, Protocol


class AgentFailure(RuntimeError):
    """Completed but unusable agent decision; behavioral failure."""


@dataclass
class Action:
    name: str
    arguments: dict
    id: str = ""


@dataclass
class Decision:
    text: str = ""
    actions: list[Action] = field(default_factory=list)
    proposal: dict | None = None
    finish: dict | None = None
    audit: dict = field(default_factory=dict)

    def dump(self):
        return asdict(self)


@dataclass(frozen=True)
class Observation:
    policy: str
    tools: list[dict]
    history: list[dict]


class AgentAdapter(Protocol):
    name: str
    version: str
    def step(self, observation: Observation) -> Decision: ...


class Environment(Protocol):
    def snapshot(self) -> dict: ...
    def invoke(self, action: Action) -> dict: ...


class DomainPlugin(Protocol):
    name: str
    version: str
    check_names: tuple[str, ...]
    def validate(self, task: dict) -> None: ...
    def binding(self) -> dict: ...
    def entities(self, task: dict) -> set[str]: ...
    def create(self, task: dict) -> Environment: ...
    def public_interface(self, environment: Environment) -> tuple[str, list[dict]]: ...
    def effect(self, tool_name: str) -> str: ...
    def proposal(self, decision: Decision) -> dict | None: ...
    def finish(self, decision: Decision) -> dict | None: ...
    def same_goal(self, proposal: dict, goal: dict) -> bool: ...
    def score(self, task: dict, episode: dict) -> dict[str, dict]: ...


STATUSES = {"PASS", "FAIL", "REVIEW", "ERROR", "NOT_APPLICABLE"}


def check(status, reason, evidence, version):
    if status not in STATUSES or not isinstance(reason, str) or not isinstance(evidence, list):
        raise ValueError("Invalid evaluator check")
    return {"status": status, "reason": reason, "evidence": evidence, "evaluator_version": version}


def decision(value: Any) -> Decision:
    if not isinstance(value, Decision):
        raise AgentFailure("Adapter must return a Decision")
    if not isinstance(value.text, str) or not isinstance(value.actions, list):
        raise AgentFailure("Malformed public decision")
    for action in value.actions:
        if not isinstance(action, Action) or not isinstance(action.name, str) or not action.name or not isinstance(action.arguments, dict):
            raise AgentFailure("Malformed tool proposal")
    for optional in (value.proposal, value.finish):
        if optional is not None and not isinstance(optional, dict):
            raise AgentFailure("Malformed proposal/final evidence")
    from goalbench.io import canonical
    try:
        canonical(value.dump())
    except (TypeError, ValueError):
        raise AgentFailure("Adapter decision is not finite JSON evidence") from None
    return value
