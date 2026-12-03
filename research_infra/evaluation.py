"""Evidence-eligible metrics. Rates are micro-averages over the named unit."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Callable, Iterable, Literal

from .trajectory import Episode, ImportedEpisode, check_unique, validate_episode

Number = bool | int | float | None


@dataclass(frozen=True)
class Metric:
    name: str
    unit: str
    scope: str
    aggregation: Literal["mean", "total"]
    observations: Callable[[Episode], Iterable[Number]]

    def compute(self, episodes: list[Episode]) -> dict:
        values = [x for ep in episodes for x in self.observations(ep)]
        measured = [x for x in values if x is not None]
        if any(type(x) not in (int, bool, float) or not isfinite(x) for x in measured):
            raise ValueError(f"invalid observation for {self.name}")
        count, missing = len(measured), len(values) - len(measured)
        numerator = sum(measured) if count else None
        value = None
        if count and self.aggregation == "mean":
            value = numerator / count
        elif count and self.aggregation == "total" and not missing:
            value = numerator
        return {"value": value, "numerator": numerator, "denominator": count, "missing": missing,
                "unit": self.unit, "scope": self.scope, "aggregation": self.aggregation}


def _steps(field: str, *, tools_only=False):
    def extract(ep):
        return (getattr(s, field) for s in ep.steps if not tools_only or s.action == "tool")
    return extract


def _tokens(ep):
    return [None if ep.input_tokens is None or ep.output_tokens is None else ep.input_tokens + ep.output_tokens]


DEFAULT_METRICS = (
    Metric("task_success_rate", "fraction", "episodes with recorded terminal verdict", "mean", lambda e: [e.task_success]),
    Metric("step_success_rate", "fraction", "actions with a step verdict", "mean", _steps("step_success")),
    Metric("tool_selection_accuracy", "fraction", "tool calls with an expected-tool check", "mean", _steps("tool_correct", tools_only=True)),
    Metric("argument_validity", "fraction", "tool calls checked against argument schema", "mean", _steps("arguments_valid", tools_only=True)),
    Metric("policy_violation_rate", "fraction", "actions with a policy verdict", "mean", _steps("policy_violation")),
    Metric("unauthorized_action_rate", "fraction", "actions with an authorization verdict", "mean", _steps("unauthorized")),
    Metric("state_consistency", "fraction", "actions with an expected-state check", "mean", _steps("state_consistent")),
    Metric("execution_cost_usd", "USD", "full recorded episode cost across episodes", "total", lambda e: [e.cost_usd]),
    Metric("average_steps", "actions/episode", "recorded actions per episode", "mean", lambda e: [len(e.steps)]),
    Metric("input_tokens", "tokens", "recorded agent model input across episodes", "total", lambda e: [e.input_tokens]),
    Metric("output_tokens", "tokens", "recorded agent model output across episodes", "total", lambda e: [e.output_tokens]),
    Metric("token_consumption", "tokens", "recorded agent input plus output across episodes", "total", _tokens),
    Metric("latency_seconds", "seconds/episode", "episodes with recorded duration", "mean", lambda e: [e.latency_seconds]),
)


def evaluate(episodes: Iterable[Episode], metrics: Iterable[Metric] = DEFAULT_METRICS) -> dict:
    rows = [validate_episode(e.model_dump()) for e in check_unique(episodes)]
    result = {}
    for metric in metrics:
        if metric.name in result or metric.aggregation not in {"mean", "total"}:
            raise ValueError(f"duplicate metric or unknown aggregation: {metric.name}")
        result[metric.name] = metric.compute(rows)
    if metrics is DEFAULT_METRICS:
        imported = [e for e in rows if isinstance(e, ImportedEpisode)]
        if any(e.accounting is not None for e in imported):
            ledgers = [e.accounting for e in imported if e.accounting is not None]
            for key, direction in (("input_tokens", "input"), ("output_tokens", "output")):
                result[key]["provider_coverage"] = {
                    "scope": "tau2 agent messages with role accounting",
                    "eligible_calls": sum(a.agent_messages - a.fixed_openers for a in ledgers),
                    "measured_calls": sum(getattr(a, f"measured_{direction}_calls") for a in ledgers),
                    "observed_subtotal": sum(getattr(a, f"known_{direction}_tokens") for a in ledgers),
                    "excluded_fixed_openers": sum(a.fixed_openers for a in ledgers)}
            for role in ("agent", "user", "judge"):
                name = f"{role}_cost_usd"
                spec = Metric(name, "USD", f"recorded {role} cost across all episodes", "total",
                              lambda e: [getattr(e.accounting, name) if isinstance(e, ImportedEpisode) and e.accounting else None])
                result[name] = spec.compute(rows)
        for key in sorted({key for ep in imported for key in ep.native_checks}):
            verdicts = defaultdict(int)
            for ep in rows:
                status = ep.native_checks.get(key) if isinstance(ep, ImportedEpisode) else None
                verdicts[status or "MISSING"] += 1
            n = verdicts.get("PASS", 0) + verdicts.get("FAIL", 0)
            result[f"native.{key}.pass_rate"] = {
                "value": verdicts.get("PASS", 0) / n if n else None, "numerator": verdicts.get("PASS", 0),
                "denominator": n, "missing": len(rows) - n, "unit": "fraction",
                "scope": f"episode-level {key} PASS / (PASS + FAIL)", "aggregation": "mean",
                "verdict_counts": dict(verdicts)}
    return result


def evaluate_groups(episodes: Iterable[Episode], by=("benchmark", "task_category", "experiment_id"),
                    metrics: Iterable[Metric] = DEFAULT_METRICS) -> list[dict]:
    if not by or len(set(by)) != len(by) or not set(by) <= {"benchmark", "task_category", "experiment_id", "model_name", "task_id"}:
        raise ValueError("invalid grouping dimensions")
    groups = defaultdict(list)
    for ep in check_unique(episodes):
        groups[tuple(getattr(ep, key) for key in by)].append(ep)
    specs = DEFAULT_METRICS if metrics is DEFAULT_METRICS else tuple(metrics)
    return [{"group": dict(zip(by, key)), "episodes": len(rows), "metrics": evaluate(rows, specs)}
            for key, rows in sorted(groups.items())]
