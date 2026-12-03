"""CPU objective adapters. These compute scalar diagnostics, with no optimizer or backend launch."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from statistics import fmean

from .credit import Token, _validated, finite, token_prefix_hashes
from .teacher import Observation, full_kl


@dataclass(frozen=True)
class Rollout:
    task_id: str
    prompt_sha256: str
    policy_version: str
    tokens: tuple[Token, ...]
    reward: float | None = None
    user_seed: int | None = None
    prompt_token_ids: tuple[int, ...] = ()
    tokenizer_sha256: str | None = None
    group_id: str | None = None

    def __post_init__(self):
        _validated(self.tokens)
        if not any(t.mask for t in self.tokens) or not self.task_id or not self.policy_version:
            raise ValueError("Missing action tokens, task or policy binding")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", self.prompt_sha256):
            raise ValueError("A rollout needs a prompt fingerprint")
        if self.reward is not None and not finite(self.reward):
            raise ValueError("Invalid rollout reward")
        if self.user_seed is not None and type(self.user_seed) is not int:
            raise ValueError("Invalid rollout environment seed")

    @property
    def id(self):
        return self.tokens[0].episode_id


def _action_tokens(row):
    return [t for t in row.tokens if t.mask]


def _observed(token, name):
    value = getattr(token, name)
    if value is None:
        raise ValueError(f"Training signal requires observed {name}")
    return value


def _group(rows, *, same_policy=True):
    if len(rows) < 2 or len({r.id for r in rows}) != len(rows):
        raise ValueError("At least two distinct rollouts are required")
    if len({(r.task_id, r.prompt_sha256) for r in rows}) != 1:
        raise ValueError("Group mixes conditioning prompts")
    if same_policy and len({r.policy_version for r in rows}) != 1:
        raise ValueError("Group mixes rollout policies")


def _score_contract(rows, fields):
    prefixes = {}
    for r in rows:
        r.__post_init__()
        if r.prompt_token_ids:
            prefixes[id(r)] = list(token_prefix_hashes(r.prompt_token_ids, (t.token_id for t in r.tokens)))
    for field in fields:
        versions, tokenizers = set(), set()
        for row in rows:
            for token in _action_tokens(row):
                _observed(token, field)
                version = token.score_models[field]
                if field == "old_logprob" and version != row.policy_version:
                    raise ValueError("Behavior logprob comes from a different rollout policy")
                if token.tokenizer_sha256 is None:
                    raise ValueError("Compared token scores require a tokenizer and prefix binding")
                if row.tokenizer_sha256 and token.tokenizer_sha256.upper() != row.tokenizer_sha256.upper():
                    raise ValueError("Score tokenizer differs from rollout tokenizer")
                if row.prompt_token_ids:
                    if token.prefix_sha256.upper() != prefixes[id(row)][token.token_position]:
                        raise ValueError("Score prefix differs from the actual trajectory")
                versions.add(version)
                tokenizers.add(token.tokenizer_sha256.upper())
        if len(versions) != 1 or len(tokenizers) != 1:
            raise ValueError(f"Mixed model versions or tokenizers for {field}")


def sft_token_losses(rollout):
    _score_contract([rollout], ["logprob"])
    return [replace(t, loss=-t.logprob, sources={**t.sources, "loss": "SFT cross entropy/" + t.sources["logprob"]})
            if t.mask else t for t in rollout.tokens]


def _nll(rows):
    _score_contract(rows, ["logprob"])
    return fmean(-_observed(t, "logprob") for row in rows for t in _action_tokens(row))


@dataclass(frozen=True)
class SFT:
    targets: tuple[Rollout, ...]

    def compute(self):
        if not self.targets:
            raise ValueError("Empty SFT target batch")
        return {"loss": _nll(self.targets), "target_tokens": sum(len(_action_tokens(r)) for r in self.targets)}


@dataclass(frozen=True)
class RSFT:
    candidates: tuple[Rollout, ...]
    threshold: float

    def compute(self):
        _group(self.candidates)
        if not finite(self.threshold) or any(r.reward is None for r in self.candidates):
            raise ValueError("RSFT needs observed scores and a finite selection threshold")
        retained = [r for r in self.candidates if r.reward >= self.threshold]
        return {"loss": _nll(retained) if retained else None, "retained": [r.id for r in retained]}


@dataclass(frozen=True)
class DPO:
    chosen: Rollout
    rejected: Rollout
    beta: float = .1

    def compute(self):
        _group([self.chosen, self.rejected], same_policy=False)
        _score_contract([self.chosen, self.rejected], ["logprob", "reference_logprob"])
        if not finite(self.beta) or self.beta <= 0:
            raise ValueError("DPO beta must be positive")
        if [t.token_id for t in self.chosen.tokens] == [t.token_id for t in self.rejected.tokens]:
            raise ValueError("Identical completions cannot define a preference pair")
        def ratio(row):
            return sum(_observed(t, "logprob") - _observed(t, "reference_logprob") for t in _action_tokens(row))
        margin = self.beta * (ratio(self.chosen) - ratio(self.rejected))
        return {"loss": max(0., -margin) + math.log1p(math.exp(-abs(margin))), "margin": margin}


def _clipped(token, advantage, clip, beta):
    new, old = _observed(token, "logprob"), _observed(token, "old_logprob")
    log_ratio = new - old
    if advantage == 0:
        objective = 0.
    else:
        bounded = min(log_ratio, math.log1p(clip)) if advantage > 0 else max(log_ratio, math.log1p(-clip))
        objective = -math.copysign(math.exp(math.log(abs(advantage)) + bounded), advantage)
    if beta:
        diff = _observed(token, "reference_logprob") - new
        objective += beta * (math.expm1(diff) - diff)
    return objective


def _policy_config(clip, beta):
    if not finite(clip) or not 0 < clip < 1 or not finite(beta) or beta < 0:
        raise ValueError("Clipping must be in (0,1) and KL coefficient nonnegative")


@dataclass(frozen=True)
class GRPO:
    candidates: tuple[Rollout, ...]
    group_size: int
    user_seed: int
    clip: float = .2
    beta: float = 0.
    eligible_terminations: tuple[str, ...] = ("ENV_TERMINAL", "completed", "MODEL_EOS_BEFORE_USER_STOP")

    def compute(self):
        from src.training.run_retail_agentic_grpo import summarize_sequential_reward_groups

        _group(self.candidates)
        _policy_config(self.clip, self.beta)
        _score_contract(self.candidates, ["logprob", "old_logprob"] + (["reference_logprob"] if self.beta else []))
        if (type(self.group_size) is not int or type(self.user_seed) is not int
                or self.group_size != len(self.candidates)
                or any(r.reward is None or r.user_seed != self.user_seed for r in self.candidates)):
            raise ValueError("Incomplete GRPO group or missing reward/seed")
        if not self.candidates[0].group_id or len({r.group_id for r in self.candidates}) != 1:
            raise ValueError("Candidates must come from the same recorded sampling group")
        if (not self.eligible_terminations or any(not isinstance(s, str) or not s for s in self.eligible_terminations)
                or any(r.tokens[-1].termination_reason not in self.eligible_terminations for r in self.candidates)):
            raise ValueError("Each rollout requires an eligible recorded termination reason")
        raw = [dict(task_id=r.task_id, user_seed=r.user_seed, reward={"reward": r.reward})
               for r in self.candidates]
        group = summarize_sequential_reward_groups(raw, self.group_size)["groups"][0]
        terms = [fmean(_clipped(t, a, self.clip, self.beta) for t in _action_tokens(r))
                 for r, a in zip(self.candidates, group["advantages"], strict=True)]
        return {"loss": fmean(terms), "advantages": dict(zip((r.id for r in self.candidates),
                                                             group["advantages"], strict=True))}


@dataclass(frozen=True)
class PPO:
    rollout: Rollout
    values: dict[int, float]
    returns: dict[int, float]
    clip: float = .2
    value_coefficient: float = .5
    beta: float = 0.

    def compute(self):
        _policy_config(self.clip, self.beta)
        _score_contract([self.rollout], ["logprob", "old_logprob"] + (["reference_logprob"] if self.beta else []))
        actions = _action_tokens(self.rollout)
        positions = {t.token_position for t in actions}
        if (set(self.values) != positions or set(self.returns) != positions
                or not all(finite(v) for v in (*self.values.values(), *self.returns.values()))
                or not finite(self.value_coefficient) or self.value_coefficient < 0):
            raise ValueError("PPO requires aligned finite values/returns and a nonnegative value coefficient")
        actor = fmean(_clipped(t, _observed(t, "advantage"), self.clip, self.beta) for t in actions)
        critic = fmean((self.values[i] - self.returns[i]) ** 2 for i in positions)
        return {"loss": actor + self.value_coefficient * critic, "policy_loss": actor, "value_mse": critic}


@dataclass(frozen=True)
class OPD:
    """Teacher forward KL on observed student-generated states with complete vocabulary scores."""
    student_rollout: Rollout
    predictions: tuple[tuple[Observation, Observation], ...]  # (teacher, student)
    current_student_version: str

    def compute(self):
        rollout = self.student_rollout
        if rollout.policy_version != self.current_student_version or not self.predictions:
            raise ValueError("OPD needs a rollout generated by the current student")
        if not rollout.prompt_token_ids or not rollout.tokenizer_sha256:
            raise ValueError("OPD needs the original prompt token IDs and tokenizer binding")
        _score_contract([rollout], ["old_logprob"])
        if len({(t.backend, t.model_version) for t, _ in self.predictions}) != 1:
            raise ValueError("Mixed teacher versions in a single objective")
        lookup = {t.token_position: t for t in _action_tokens(rollout)}
        seen, terms = set(), []
        for teacher, student in self.predictions:
            b = student.binding
            token = lookup.get(b.token_position)
            if (student.model_version != self.current_student_version or token is None or b.episode_id != rollout.id
                    or b.token_id != token.token_id or b.token_position in seen):
                raise ValueError("OPD requires a unique teacher target at the bound student action")
            if (b.prefix_sha256 != token.prefix_sha256.upper()
                    or b.tokenizer_sha256 != rollout.tokenizer_sha256.upper()
                    or any(t >= b.vocab_size for t in rollout.prompt_token_ids)):
                raise ValueError("Teacher target is conditioned on a different student prefix")
            terms.append(full_kl(teacher, student))
            seen.add(b.token_position)
        return {"loss": fmean(terms), "supervised_positions": sorted(seen)}


ADAPTERS = {"SFT": SFT, "RSFT": RSFT, "DPO": DPO, "GRPO": GRPO, "PPO": PPO, "OPD": OPD}


def evaluate_objective(adapter):
    if type(adapter) not in ADAPTERS.values():
        raise ValueError("Unregistered training adapter")
    try:
        result = adapter.compute()
    except OverflowError as exc:
        raise ValueError("Objective exceeds numeric range") from exc
    if result["loss"] is not None and not finite(result["loss"]):
        raise ValueError("Nonfinite objective")
    return {"method": type(adapter).__name__, "objective_version": "1", "parameters_updated": False, **result}
