"""Shared immutable contracts; no business-domain or framework imports."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Task:
    task_id: str
    seed: int
    prompt: str


@dataclass(frozen=True)
class PolicySnapshot:
    version: int
    backend: str
    state_json: str  # Immutable JSON; real model adapters should use artifact references.

    @property
    def sha256(self) -> str:
        return digest(asdict(self))

    def state(self) -> dict:
        return json.loads(self.state_json)


@dataclass(frozen=True)
class Decision:
    tool: str
    arguments_json: str
    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]


@dataclass(frozen=True)
class StepResult:
    observation_json: str
    observation_ids: tuple[int, ...]
    done: bool
    reward: float | None


@dataclass(frozen=True)
class Transition:
    decision: Decision
    result: StepResult


@dataclass(frozen=True)
class Trajectory:
    sample_id: str
    group_id: str
    task_id: str
    candidate_index: int
    policy_version: int
    policy_sha256: str
    backend: str
    seed: int
    token_ids: tuple[int, ...]
    model_mask: tuple[int, ...]
    behavior_logprobs: tuple[float, ...]  # Observations use placeholders masked out of loss.
    transitions: tuple[Transition, ...]
    reward: float
    stop_reason: str
    prompt_token_ids: tuple[int, ...] = ()
    tokenizer_sha256: str | None = None

    def validate(self) -> None:
        if self.backend == "hf_causal_lm":
            if not self.prompt_token_ids or not self.tokenizer_sha256:
                raise ValueError("Language-model trajectory needs exact prompt and tokenizer binding")
            if any(type(x) is not int or x < 0 for x in self.prompt_token_ids):
                raise ValueError("Invalid prompt token IDs")
        size = len(self.token_ids)
        if size == 0 or len(self.model_mask) != size or len(self.behavior_logprobs) != size:
            raise ValueError("Token/mask/logprob lengths differ or are empty")
        if any(type(x) is not int or x not in (0, 1) for x in self.model_mask) or not any(self.model_mask):
            raise ValueError("Invalid model mask")
        if not all(math.isfinite(x) for x in (*self.behavior_logprobs, self.reward)):
            raise ValueError("Nonfinite trajectory values")
        if any(type(t) is not int or t < 0 for t in self.token_ids):
            raise ValueError("Invalid token IDs")
        if self.stop_reason != "ENV_TERMINAL" or not self.transitions or not self.transitions[-1].result.done:
            raise ValueError("Incomplete trajectory cannot enter a training group")
        if self.transitions[-1].result.reward != self.reward:
            raise ValueError("Terminal reward mismatch")
        expected_tokens, expected_mask, expected_logps = [], [], []
        for index, transition in enumerate(self.transitions):
            action, result = transition.decision, transition.result
            if len(action.token_ids) != len(action.logprobs) or not action.token_ids:
                raise ValueError("Invalid decision token/logprob alignment")
            if result.done != (index == len(self.transitions) - 1):
                raise ValueError("Invalid termination ordering")
            expected_tokens.extend((*action.token_ids, *result.observation_ids))
            expected_mask.extend([1] * len(action.token_ids) + [0] * len(result.observation_ids))
            expected_logps.extend((*action.logprobs, *([0.0] * len(result.observation_ids))))
        if (tuple(expected_tokens), tuple(expected_mask), tuple(expected_logps)) != (
            self.token_ids, self.model_mask, self.behavior_logprobs
        ):
            raise ValueError("Flat training view differs from actual transitions")


@dataclass(frozen=True)
class RolloutGroup:
    group_id: str
    task_id: str
    policy_version: int
    trajectories: tuple[Trajectory, ...]

    def validate(self, size: int, snapshot: PolicySnapshot) -> None:
        if size < 2 or len(self.trajectories) != size:
            raise ValueError("Incomplete GRPO group")
        if self.policy_version != snapshot.version:
            raise ValueError("Stale policy version")
        if {r.candidate_index for r in self.trajectories} != set(range(size)):
            raise ValueError("Missing or duplicate candidate index")
        if len({r.sample_id for r in self.trajectories}) != size:
            raise ValueError("Duplicate sample ID")
        for row in self.trajectories:
            row.validate()
            if (row.group_id, row.task_id, row.policy_version, row.policy_sha256, row.backend) != (
                self.group_id, self.task_id, snapshot.version, snapshot.sha256, snapshot.backend
            ):
                raise ValueError("Mixed task/group/policy identity")

