"""Rule-based candidate diagnoses with immutable evidence and review overlays."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Iterable

from contracts.json_io import canonical_json_sha256

from .trajectory import SYSTEM_STOPS, Episode, ImportedEpisode, ImportedStep, check_unique, episode_digest, validate_episode


# One primary candidate per step. Retain all triggered checks as evidence.
RULES = (
    ("environment_failure", True, "Environment Failure"),
    ("planning_correct", False, "Planning Failure"),
    ("tool_correct", False, "Tool Selection Failure"),
    ("arguments_valid", False, "Argument Generation Failure"),
    ("unauthorized", True, "Policy Violation"),
    ("policy_violation", True, "Policy Violation"),
    ("state_consistent", False, "State Tracking Failure"),
    ("step_success", False, "Goal Completion Failure"),
)


def analyze_failures(episodes: Iterable[Episode]) -> list[dict]:
    findings = []
    for row in check_unique(episodes):
        ep = validate_episode(row.model_dump())
        candidates = []
        for step in ep.steps:
            hits = [(field, category) for field, trigger, category in RULES if getattr(step, field) is trigger]
            if isinstance(step, ImportedStep) and step.execution == "unavailable":
                hits.append(("tool_unavailable", "Tool Selection Failure"))
            if hits:
                candidates.append((step.step_id, hits[0][1], [field for field, _ in hits], step.source_pointer))
        if ep.termination_reason in SYSTEM_STOPS and not any(c[1] == "Environment Failure" for c in candidates):
            candidates.append((None, "Environment Failure", ["termination_reason"], ep.source_pointer))
        if isinstance(ep, ImportedEpisode):
            for category, names in (
                ("Policy Violation", ("retail.authorization_policy", "retail.proposal_policy")),
                ("State Tracking Failure", ("retail.state_integrity",)),
            ):
                hits = [name for name in names if ep.native_checks.get(name) == "FAIL"]
                if hits and not any(c[1] == category for c in candidates):
                    candidates.append((None, category, hits, "/score/checks/" + hits[0]))
        if ep.task_success is False and not candidates:
            native = isinstance(ep, ImportedEpisode) and ep.native_checks.get("retail.terminal") == "FAIL"
            candidates.append((None, "Goal Completion Failure", ["retail.terminal"] if native else ["task_success"],
                               "/score/checks/retail.terminal" if native else ep.source_pointer))
        if not candidates:
            continue
        digest = episode_digest(ep)
        for step_id, category, checks, pointer in candidates:
            case = {"experiment_id": ep.experiment_id, "model_name": ep.model_name,
                    "episode_id": ep.episode_id, "task_id": ep.task_id, "step_id": step_id,
                    "category": category, "triggered_checks": checks, "rule_version": "step-checks-v1",
                    "episode_sha256": digest, "source_sha256": ep.source_sha256, "source_pointer": pointer,
                    "source_line": ep.source_line}
            findings.append({**case, "candidate_id": canonical_json_sha256(case), "status": "PENDING_REVIEW"})
    return findings


def failure_counts(candidates: Iterable[dict]) -> list[dict]:
    """Counts are candidate locations, grouped by run and model."""
    counts, seen = Counter(), set()
    for row in candidates:
        if row["candidate_id"] in seen:
            raise ValueError("duplicate failure candidate")
        seen.add(row["candidate_id"])
        counts[(row["experiment_id"], row["model_name"], row["category"])] += 1
    return [{"experiment_id": run, "model_name": model, "category": category, "candidate_count": n}
            for (run, model, category), n in sorted(counts.items())]


def review_finding(candidate: dict, *, reviewer: str, verdict: str, rationale: str) -> dict:
    """Make a separate review record; source candidate and training eligibility are untouched."""
    if verdict not in {"CONFIRMED", "FALSE_POSITIVE", "INSUFFICIENT_EVIDENCE"}:
        raise ValueError("unsupported review verdict")
    if not reviewer.strip() or not rationale.strip():
        raise ValueError("reviewer and rationale required")
    payload = {k: v for k, v in candidate.items() if k not in {"candidate_id", "status"}}
    if candidate["candidate_id"] != canonical_json_sha256(payload):
        raise ValueError("candidate identity mismatch")
    return {"candidate_id": candidate["candidate_id"], "episode_sha256": candidate["episode_sha256"],
            "verdict": verdict, "reviewer": reviewer, "rationale": rationale,
            "reviewed_at": datetime.now(timezone.utc).isoformat(), "training_release_allowed": False}
