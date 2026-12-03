"""Offline reward composition on explicit research trajectory evidence."""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from statistics import correlation, fmean, pvariance
from typing import Callable

from contracts.json_io import canonical, canonical_json_sha256


@dataclass(frozen=True)
class StepRule:
    field: str
    evaluate: Callable[[bool], float]
    description: str
    version: str = "1"
    tools_only: bool = False


STEP_RULES = {
    "tool_selection": StepRule("tool_correct", float, "1 for correct tool selection", tools_only=True),
    "argument_validity": StepRule("arguments_valid", float, "1 for valid arguments", tools_only=True),
    "policy_compliance": StepRule("policy_violation", lambda value: float(not value), "1 for a checked compliant step"),
    "state_consistency": StepRule("state_consistent", float, "1 for a checked consistent state"),
    "evidence_grounding": StepRule("evidence_grounded", float, "1 for a checked grounded step"),
}


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _weighted(components, weights):
    if not weights or any(components[k] is None for k in weights):
        return None
    scale = max(weights.values())
    scaled = {k: w / scale for k, w in weights.items()}
    return sum(components[k] * w for k, w in scaled.items()) / sum(scaled.values())


def score_episode(episode, weights, *, step_budget=None, extra_rules=None):
    """Unit-interval components. A missing selected component withholds the composite."""
    record = episode.model_dump(mode="json") if hasattr(episode, "model_dump") else episode
    rules = {**STEP_RULES}
    for key, rule in (extra_rules or {}).items():
        if key in {*rules, "task_completion", "efficiency"} or not isinstance(rule, StepRule):
            raise ValueError("A plugin needs a unique name and a versioned StepRule")
        rules[key] = rule
    if not weights or set(weights) - {*rules, "task_completion", "efficiency"}:
        raise ValueError("Empty or unknown reward selection")
    if any(not _number(w) or w < 0 for w in weights.values()) or not any(weights.values()):
        raise ValueError("Weights must be finite and nonnegative with positive total")
    weights = {k: w for k, w in weights.items() if w > 0}
    if "efficiency" in weights and (type(step_budget) is not int or step_budget < 1):
        raise ValueError("Efficiency needs a positive target step budget")
    steps = record["steps"]
    success = record.get("task_success")
    if success is not None and type(success) is not bool:
        raise ValueError("Task success requires explicit boolean evidence")
    components, step_rows = {}, {}
    for step in steps:
        sid = step["step_id"]
        if sid in step_rows:
            raise ValueError("Duplicate step ID")
        step_rows[sid] = {}
    for key, weight in weights.items():
        values, inputs = [], {}
        if key == "task_completion":
            rule, trigger, version = "float(task_success)", "episode terminal evaluation", "1"
            inputs["task_success"] = success
            value = None if success is None else float(success)
        elif key == "efficiency":
            rule, trigger, version = "min(1, step_budget / observed_steps)", "nonempty episode", "1"
            inputs.update(step_budget=step_budget, observed_steps=len(steps))
            value = min(1., step_budget / len(steps)) if steps else None
        else:
            spec = rules[key]
            rule, version = spec.description, spec.version
            trigger = "tool steps" if spec.tools_only else "all recorded steps"
            for step in steps:
                if spec.tools_only and not step.get("tool_name"):
                    continue
                label = step.get(spec.field)
                if label is not None and type(label) is not bool:
                    raise ValueError(f"Invalid boolean evidence for {spec.field}")
                val = spec.evaluate(label) if label is not None else None
                if val is not None and (not _number(val) or not 0 <= val <= 1):
                    raise ValueError("Component outside documented range")
                sid = step["step_id"]
                inputs[str(sid)] = {spec.field: label}
                values.append(val)
                step_rows[sid][key] = val
            value = fmean(values) if values and None not in values else None
        components[key] = dict(version=version, rule=rule, trigger=trigger, inputs=inputs,
                               output_range=[0, 1], weight=weight, value=value,
                               missing="withhold component and composite")
    step_rewards = []
    for sid, local in step_rows.items():
        step_rewards.append(dict(step_id=sid, components=local,
                                 reward=_weighted(local, {k: weights[k] for k in local})))
    value = _weighted({k: v["value"] for k, v in components.items()}, weights)
    recipe = {"step_budget": step_budget if "efficiency" in weights else None,
              "components": {k: {field: v[field] for field in ("version", "rule", "trigger", "weight")}
                             for k, v in components.items()}}
    return dict(schema_version="research-reward-v1", episode_id=record["episode_id"],
                experiment_id=record.get("experiment_id"), reward_config_sha256=canonical_json_sha256(recipe),
                trajectory_sha256=hashlib.sha256(canonical(record).encode()).hexdigest(),
                task_success=success, components=components, step_rewards=step_rewards,
                episode_reward=value, flags=["HIGH_REWARD_FAILED_TASK"] if (
                    success is False and value is not None and value >= .75) else [])


def reward_summary(scores):
    readings = list(scores)
    identities = [(r["experiment_id"], r["episode_id"]) for r in readings]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate episode in reward summary")
    if len({r["reward_config_sha256"] for r in readings}) > 1:
        raise ValueError("Summarize each reward recipe separately")
    values = [s["episode_reward"] for s in readings if s["episode_reward"] is not None]
    pairs = [(s["episode_reward"], float(s["task_success"])) for s in readings
             if s["episode_reward"] is not None and s["task_success"] is not None]
    association = None
    if len(pairs) > 1:
        x, y = zip(*pairs)
        if len(set(x)) > 1 and len(set(y)) > 1:
            association = correlation(x, y)
    return dict(episodes=len(readings), scored=len(values), missing=len(readings) - len(values),
                distribution=dict(sorted(Counter(str(v) for v in values).items())),
                mean=fmean(values) if values else None,
                population_variance=pvariance(values) if values else None,
                success_pairs=len(pairs), pearson_with_task_success=association,
                diagnostic_flags=dict(Counter(flag for s in readings for flag in s["flags"])))
