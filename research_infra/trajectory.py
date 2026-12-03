"""Versioned portable episode records. Legacy inputs are read-only projections."""
from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import datetime
from math import fsum
from pathlib import Path
from typing import Annotated, Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from contracts.json_io import canonical, canonical_json_sha256
from research_infra._artifact_io import publish_new
from research_infra._versions import safe_research_value

Name = Annotated[str, Field(pattern=r"^[\w./:@+-]+$", min_length=1, max_length=240)]
Count = Annotated[int, Field(ge=0)]
Measured = Annotated[FiniteFloat, Field(ge=0)]
SYSTEM_STOPS = frozenset({"infrastructure_error", "agent_error", "user_error", "unexpected_error"})


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    @field_validator("timestamp", check_fields=False)
    @classmethod
    def parse_timestamp(cls, value):
        if value is not None:
            datetime.fromisoformat(value)
        return value


class Step(Record):
    step_id: Count
    action_id: Name
    action: Literal["tool", "message"]
    timestamp: str | None = None
    observation: dict[str, Any] | None = None
    tool_name: Name | None = None
    tool_arguments: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    environment_state: dict[str, Any] | None = None
    reward: FiniteFloat | None = None
    step_success: bool | None = None
    tool_correct: bool | None = None
    arguments_valid: bool | None = None
    policy_violation: bool | None = None
    unauthorized: bool | None = None
    state_consistent: bool | None = None
    evidence_grounded: bool | None = None
    planning_correct: bool | None = None
    environment_failure: bool | None = None
    source_pointer: str | None = None

    @model_validator(mode="after")
    def check_tool(self):
        if self.action == "tool" and not self.tool_name:
            raise ValueError("tool step requires tool_name")
        if self.action == "message" and any(v is not None for v in (
            self.tool_name, self.tool_arguments, self.tool_result, self.tool_correct, self.arguments_valid,
        )):
            raise ValueError("message step cannot carry tool evidence")
        return self


class PayloadProfile(Record):
    """Explicitly approved structural fields. Never ask arbitrary text to redact itself."""
    version: Name
    fields: dict[Literal["observation", "tool_arguments", "tool_result", "environment_state"],
                 dict[Name, Literal["integer", "boolean", "number"] | list[Name]]]

    @model_validator(mode="after")
    def valid(self):
        safe_research_value(self.model_dump())
        for field_rules in self.fields.values():
            for name, rule in field_rules.items():
                if name.casefold() in {"email", "phone", "address", "ssn", "card_number"}:
                    raise ValueError("Personal data field cannot enter a portable profile")
                if isinstance(rule, list) and (not rule or len(set(rule)) != len(rule)):
                    raise ValueError("Enum requires distinct allowed symbols")
        return self


class Episode(Record):
    schema_version: Literal["research-episode-v1"] = "research-episode-v1"
    experiment_id: Name
    episode_id: Name
    task_id: Name
    model_name: Name
    benchmark: Name
    task_category: Name
    timestamp: str | None = None
    termination_reason: Name | None = None
    steps: list[Step]
    task_success: bool | None = None
    reward: FiniteFloat | None = None
    latency_seconds: Measured | None = None
    cost_usd: Measured | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    # The raw file remains in its original store. Resolve the pointer against
    # a file with this exact content hash, or against the stated JSONL line.
    source_sha256: Annotated[str, Field(pattern=r"^[a-fA-F0-9]{64}$")] | None = None
    source_pointer: str | None = None
    source_line: Annotated[int, Field(ge=1)] | None = None
    payload_policy: Literal["metadata-only", "counter-integers-v1", "approved-fields-v1"] = "metadata-only"
    payload_profile: PayloadProfile | None = None

    @model_validator(mode="after")
    def check_identity(self):
        if (self.payload_policy == "approved-fields-v1") != (self.payload_profile is not None):
            raise ValueError("Select a versioned profile to retain approved payload fields")
        if [s.step_id for s in self.steps] != list(range(len(self.steps))):
            raise ValueError("step_id must follow contiguous zero-based action order")
        if len({s.action_id for s in self.steps}) != len(self.steps):
            raise ValueError("duplicate action_id within episode")
        if (self.source_pointer is not None or self.source_line is not None) and self.source_sha256 is None:
            raise ValueError("source positions require a file hash")
        return self


class ImportedStep(Step):
    execution: Literal["executed", "intercepted", "unavailable", "no_receipt"] | None = None
    receipt_pointer: str | None = None


class Accounting(Record):
    """Role costs in USD and coverage of agent calls represented by the message history."""
    agent_cost_usd: Measured | None = None
    user_cost_usd: Measured | None = None
    judge_cost_usd: Measured | None = None
    agent_messages: Count
    fixed_openers: Count
    measured_input_calls: Count
    measured_output_calls: Count
    known_input_tokens: Count
    known_output_tokens: Count
    receipt_hashes: dict[str, Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(default_factory=dict)


class ImportedEpisode(Episode):
    schema_version: Literal["research-episode-v2"] = "research-episode-v2"
    steps: list[ImportedStep]
    accounting: Accounting | None = None
    # Verdicts stay at their native episode scope. Their pointers are
    # /score/checks/<name> within the bound (compressed file hash, JSONL line).
    native_checks: dict[Name, Literal["PASS", "FAIL", "ERROR", "REVIEW", "NOT_APPLICABLE"]] = Field(default_factory=dict)
    review_status: Literal["PROVISIONAL"] | None = None

    @model_validator(mode="after")
    def consistent_accounting(self):
        a = self.accounting
        if a is None:
            return self
        calls = a.agent_messages - a.fixed_openers
        if not 0 <= a.fixed_openers <= 1 or not (0 <= a.measured_input_calls <= calls and 0 <= a.measured_output_calls <= calls):
            raise ValueError("Invalid agent usage coverage")
        if ((a.known_input_tokens if calls == a.measured_input_calls else None) != self.input_tokens or
                (a.known_output_tokens if calls == a.measured_output_calls else None) != self.output_tokens):
            raise ValueError("Agent token totals disagree with provider coverage")
        costs = a.agent_cost_usd, a.user_cost_usd, a.judge_cost_usd
        if self.cost_usd != (fsum(costs) if None not in costs else None):
            raise ValueError("Full episode cost requires all three measured role costs")
        return self


def validate_episode(data):
    cls = ImportedEpisode if data.get("schema_version") == "research-episode-v2" else Episode
    return cls.model_validate(data)


def _safe_row(episode: Episode) -> dict:
    """Persist opaque metadata by default or retain only explicitly allowed structural values."""
    row = validate_episode(episode.model_dump()).model_dump()
    keys = {"observation": {"value", "target"}, "tool_arguments": {"delta"},
            "tool_result": {"value"}, "environment_state": {"value"}}
    for step in row["steps"]:
        for field, permitted in keys.items():
            value = step[field]
            if row["payload_policy"] == "metadata-only":
                step[field] = None
            elif row["payload_policy"] == "approved-fields-v1" and value is not None:
                kept = {}
                for name, rule in row["payload_profile"]["fields"].get(field, {}).items():
                    if name not in value:
                        continue
                    item = value[name]
                    valid = (item in rule if isinstance(rule, list) else
                             type(item) in {"integer": (int,), "boolean": (bool,), "number": (int, float)}[rule])
                    if not valid:
                        raise ValueError(f"Value outside payload profile: {field}/{name}")
                    kept[name] = item
                step[field] = kept
            elif value is not None and (set(value) - permitted or any(type(v) is not int for v in value.values())):
                raise ValueError(f"non-counter payload in {field}")
    safe_research_value(row)
    return row


def episode_digest(episode: Episode) -> str:
    """Bind references to the same portable projection that the JSONL writer publishes."""
    return canonical_json_sha256(_safe_row(episode))


def check_unique(episodes: Iterable[Episode]) -> list[Episode]:
    rows = list(episodes)
    keys = {(ep.experiment_id, ep.episode_id) for ep in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate experiment_id/episode_id")
    return rows


def write_episodes(path: Path, episodes: Iterable[Episode]) -> None:
    """Publish a new JSONL file atomically, including when two writers race."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                                     encoding="utf-8", newline="\n") as temp:
        temp_path = Path(temp.name)
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
            for episode in check_unique(episodes):
                stream.write(canonical(_safe_row(episode)) + "\n")
        publish_new(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _legacy_row(row: dict, digest: str, line: int) -> Episode:
    # src/trajectory/schema.py defaults missing reward to zero. A historical
    # export alone cannot establish either a measured reward or task failure.
    if set(row) != {"task_id", "messages", "tool_calls", "tool_results", "reward"}:
        raise ValueError("unsupported episode schema")
    if any(not isinstance(row[key], list) for key in ("messages", "tool_calls", "tool_results")):
        raise ValueError("invalid legacy trajectory")
    actions = [(s["step"], "tool", i, s) for i, s in enumerate(row["tool_calls"])]
    tool_turns = {a[0] for a in actions}
    actions.extend((s["step"], "message", i, s) for i, s in enumerate(row["messages"])
                   if s["role"] == "assistant" and s["step"] not in tool_turns)
    steps = [Step(step_id=j, action_id=f"a{j}", action=kind, tool_name=s.get("tool_name") or "UNKNOWN"
                  if kind == "tool" else None,
                  source_pointer=f"/{'tool_calls' if kind == 'tool' else 'messages'}/{i}")
             for j, (_, kind, i, s) in enumerate(sorted(actions, key=lambda a: a[0]))]
    return Episode(experiment_id="legacy-" + digest[:16], episode_id=f"line-{line}", task_id=str(row["task_id"]),
                   model_name="UNKNOWN", benchmark="tau2-retail-legacy", task_category="UNKNOWN", steps=steps,
                   source_sha256=digest, source_line=line)


def import_tau2(path: Path, *, record_index: int = 0, experiment_id: str | None = None) -> Episode:
    """Project one real returned_results.json simulation without copying customer text or DBs."""
    from contracts.trace import resolve_ref
    from evaluation.evidence_adapter import _assert_working_pool_scope
    from evaluation.trace_projection import project_source
    from .tau2_accounting import account

    path = Path(path)
    bundle = project_source(path, format_name="tau2", record_index=record_index)
    ref = bundle.events[0].source_refs[0]
    record = resolve_ref(ref)
    # Check the envelope too: its model name is separate from simulation info.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest().upper() != ref.file.sha256.upper():
        raise ValueError("raw file changed during import")
    envelope = json.loads(raw)
    _assert_working_pool_scope(envelope, "tau2 envelope")
    info = envelope.get("info") or {}
    if (info.get("environment_info") or {}).get("domain_name") != "retail":
        raise ValueError("expected a tau2 Retail artifact")
    steps = []
    for i, message in enumerate(record["messages"]):
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls") or []
        for k, call in enumerate(calls or [None]):
            j = len(steps)
            steps.append(ImportedStep(step_id=j, action_id=f"a{j}", action="tool" if call else "message",
                              tool_name=call["name"] if call else None, timestamp=message.get("timestamp"),
                              source_pointer=f"{ref.pointer}/messages/{i}" + (f"/tool_calls/{k}" if call else "")))
    reward = (record.get("reward_info") or {}).get("reward")
    if reward is not None and type(reward) not in (int, float):
        raise ValueError("invalid recorded task reward")
    model = (info.get("agent_info") or {}).get("llm") or bundle.manifest.model
    reason = record.get("termination_reason")
    accounting, totals = account(path, envelope, record)
    return ImportedEpisode(experiment_id=experiment_id or bundle.manifest.run_id,
                   episode_id=bundle.manifest.episode_id, task_id=bundle.manifest.task_id,
                   model_name=model, benchmark="tau2-retail", task_category="UNKNOWN",
                   timestamp=record.get("timestamp"), termination_reason=reason,
                   steps=steps, reward=reward, task_success=reward == 1 if reward is not None and reason not in SYSTEM_STOPS else None,
                   latency_seconds=record.get("duration"), source_sha256=ref.file.sha256, source_pointer=ref.pointer,
                   accounting=accounting, **totals)


def read_episodes(path: Path, **filters: str) -> list[Episode]:
    """Read portable JSONL, a legacy Retail export or a native GoalBench JSONL gzip."""
    if not filters.keys() <= {"experiment_id", "task_id", "episode_id", "benchmark", "model_name", "task_category"}:
        raise ValueError("unsupported trajectory filter")
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if raw.startswith(b"\x1f\x8b"):
        from .goalbench_trajectory import read_archive

        rows = [ep for ep, _ in read_archive(Path(path), raw, digest)]
        return [ep for ep in rows if all(getattr(ep, k) == value for k, value in filters.items())]
    rows = []
    for line, text in enumerate(raw.decode("utf-8-sig").split("\n"), start=1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError("expected JSON object")
            if "schema_version" in row:
                ep = validate_episode(row)
                if _safe_row(ep) != ep.model_dump():
                    raise ValueError("stored payload exceeds its declared field profile")
            else:
                ep = _legacy_row(row, digest, line)
            rows.append(ep)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid episode on line {line}: {exc}") from exc
    return [ep for ep in check_unique(rows) if all(getattr(ep, k) == value for k, value in filters.items())]
