"""Observed token evidence and explicit, replaceable credit rules."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
import re

from contracts.json_io import canonical


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def token_prefix_hashes(prompt_ids, completion_ids):
    """Hash each causal prefix as canonical JSON without repeatedly encoding the history."""
    prompt = tuple(prompt_ids)
    if not prompt or any(type(i) is not int or i < 0 for i in prompt):
        raise ValueError("Nonempty prompt token IDs required")
    digest = hashlib.sha256(canonical(list(prompt))[:-1].encode())
    for token in completion_ids:
        if type(token) is not int or token < 0:
            raise ValueError("Invalid completion token ID")
        snapshot = digest.copy()
        snapshot.update(b"]")
        yield snapshot.hexdigest().upper()
        digest.update(f",{token}".encode())


@dataclass(frozen=True)
class Token:
    episode_id: str
    step_id: int
    action_id: str | None
    token_position: int
    token_id: int
    mask: bool
    source: str
    token_text: str | None = None
    termination_reason: str | None = None
    logprob: float | None = None
    old_logprob: float | None = None
    reference_logprob: float | None = None
    teacher_logprob: float | None = None
    reward: float | None = None
    advantage: float | None = None
    loss: float | None = None
    sources: dict[str, str] = field(default_factory=dict)
    score_models: dict[str, str] = field(default_factory=dict)
    tokenizer_sha256: str | None = None
    prefix_sha256: str | None = None

    def __post_init__(self):
        if (not isinstance(self.episode_id, str) or not self.episode_id
                or not isinstance(self.source, str) or not self.source or type(self.mask) is not bool):
            raise ValueError("Token identity, origin and a boolean mask are required")
        if any(type(x) is not int or x < 0 for x in (self.step_id, self.token_position, self.token_id)):
            raise ValueError("Invalid token index")
        if self.mask and (not isinstance(self.action_id, str) or not self.action_id):
            raise ValueError("An action token needs an action binding")
        if (self.tokenizer_sha256 is None) != (self.prefix_sha256 is None):
            raise ValueError("Score alignment needs both tokenizer and prefix hashes")
        for digest in (self.tokenizer_sha256, self.prefix_sha256):
            if digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest)):
                raise ValueError("Invalid token binding hash")
        for k in ("logprob", "old_logprob", "reference_logprob", "teacher_logprob", "reward", "advantage", "loss"):
            value = getattr(self, k)
            if value is not None and (not self.mask or not finite(value) or not isinstance(self.sources.get(k), str)
                                      or not self.sources[k].strip()):
                raise ValueError(f"Invalid or unsourced {k}")
            if value is not None and k.endswith("logprob") and value > 0:
                raise ValueError(f"Positive {k}")
            if value is not None and k.endswith("logprob") and (
                    not isinstance(self.score_models.get(k), str) or not self.score_models[k].strip()):
                raise ValueError(f"Missing model version for {k}")

    def to_dict(self):
        return asdict(self)


def _validated(tokens):
    rows = tuple(tokens)
    if not rows or len({row.episode_id for row in rows}) != 1:
        raise ValueError("Expected one nonempty tokenized episode")
    if [row.token_position for row in rows] != list(range(len(rows))):
        raise ValueError("Token positions must be contiguous in original order")
    actions = {}
    for row in rows:
        row.__post_init__()  # Validate mutable JSON provenance mappings at consumption as well.
        if row.mask and actions.setdefault(row.action_id, row.step_id) != row.step_id:
            raise ValueError("Action ID spans different steps")
    return rows


def from_mini_trajectory(trajectory):
    """Read mini-agent-rl's validated Decision/StepResult, preserving its original token IDs."""
    trajectory.validate()
    rows = []
    hashes = (list(token_prefix_hashes(trajectory.prompt_token_ids, trajectory.token_ids))
              if trajectory.tokenizer_sha256 else None)
    for step_id, transition in enumerate(trajectory.transitions):
        decision, result = transition.decision, transition.result
        action_id = f"{trajectory.sample_id}/{step_id}"
        for token_id, logp in zip(decision.token_ids, decision.logprobs, strict=True):
            rows.append(Token(trajectory.sample_id, step_id, action_id, len(rows), token_id, True,
                              "mini_agent_rl.Decision", old_logprob=logp,
                              sources={"old_logprob": f"behavior_policy:{trajectory.policy_sha256}"},
                              score_models={"old_logprob": trajectory.policy_sha256},
                              tokenizer_sha256=trajectory.tokenizer_sha256,
                              prefix_sha256=hashes[len(rows)] if hashes else None))
        for token_id in result.observation_ids:
            rows.append(Token(trajectory.sample_id, step_id, None, len(rows), token_id, False,
                              "mini_agent_rl.StepResult.observation_ids"))
    rows[-1] = replace(rows[-1], termination_reason=trajectory.stop_reason)
    return _validated(rows)


def assign_credit(tokens, *, mode, values, origin="caller evidence"):
    """Conserve each reward's mass. Step/action spans share it; episode uses only its last action token."""
    rows = _validated(tokens)
    keys = {"episode": "episode_id", "step": "step_id", "action": "action_id", "token": "token_position"}
    if mode not in keys or not origin:
        raise ValueError("Unknown credit rule or missing origin")
    eligible = defaultdict(list)
    for row in rows:
        if row.mask:
            eligible[getattr(row, keys[mode])].append(row.token_position)
    if set(values) - eligible.keys() or any(not finite(v) for v in values.values()):
        raise ValueError("Credit references masked, absent or nonfinite evidence")
    rewards = {}
    for key, value in values.items():
        positions = eligible[key][-1:] if mode == "episode" else eligible[key]
        for pos in positions:
            rewards[pos] = value / len(positions)
    out = []
    for row in rows:
        sources = {k: v for k, v in row.sources.items() if k not in {"reward", "advantage", "loss"}}
        if row.token_position in rewards:
            sources["reward"] = f"{origin}/{mode}-credit-v1"
        out.append(replace(row, reward=rewards.get(row.token_position), advantage=None, loss=None, sources=sources))
    return out


def assign_advantage(tokens, *, mode, baseline=None, group_advantage=None, origin):
    """Process uses a provided token-level baseline. Outcome broadcasts only a group advantage."""
    rows = _validated(tokens)
    if mode == "process":
        eligible = {r.token_position for r in rows if r.reward is not None}
        if group_advantage is not None or not isinstance(baseline, dict) or set(baseline) != eligible:
            raise ValueError("One aligned baseline per credited token is required")
        if any(not finite(v) for v in baseline.values()):
            raise ValueError("Invalid token baseline")
    elif mode != "outcome" or not finite(group_advantage) or baseline is not None:
        raise ValueError("Outcome mode requires a computed group advantage")
    if not origin:
        raise ValueError("Advantage inputs need a source binding")
    out = []
    for r in rows:
        sources = {k: v for k, v in r.sources.items() if k not in {"advantage", "loss"}}
        value = None
        if mode == "process" and r.reward is not None:
            value = r.reward - baseline[r.token_position]
        if mode == "outcome" and r.mask:
            value = group_advantage
        if value is not None:
            sources["advantage"] = f"{origin}/{mode}-advantage-v1"
        out.append(replace(r, advantage=value, loss=None, sources=sources))
    return out
