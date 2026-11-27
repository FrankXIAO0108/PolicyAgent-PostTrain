"""Read-only trace sidecars with explicit provenance, never training approval."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from contracts.episode import EvidenceRef


class TraceRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    file: EvidenceRef
    pointer: str = ""
    jsonl_line: int | None = Field(default=None, ge=1, strict=True)

    @field_validator("pointer")
    @classmethod
    def valid_pointer(cls, value: str) -> str:
        if value and not value.startswith("/"):
            raise ValueError("JSON pointer must be empty or start with '/'")
        if re.search(r"~(?![01])", value):
            raise ValueError("JSON pointer only permits '~0' and '~1' escapes")
        return value


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    seq: int = Field(ge=0, strict=True)
    event_id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    origin: Literal["USER", "MODEL", "HARNESS", "ENVIRONMENT", "VERIFIER", "REWARD", "UNKNOWN"]
    visibility: Literal["MODEL_PUBLIC", "RUNTIME_PRIVATE", "EVALUATION_PRIVATE"]
    source_refs: list[TraceRef] = Field(min_length=1)
    caused_by: list[str] = Field(default_factory=list)
    time: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class TraceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["policy-harness-trace-v1"] = "policy-harness-trace-v1"
    projection_version: Literal["trace-projection-v1"] = "trace-projection-v1"
    source_format: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    identity_origin: str = Field(min_length=1)
    model: str = "UNKNOWN"
    guard_mode: Literal["OFF", "AUDIT", "ENFORCE", "UNKNOWN"] = "UNKNOWN"
    sources: list[EvidenceRef] = Field(min_length=1)
    source_record_sha256: str = Field(pattern=r"^[A-Fa-f0-9]{64}$")
    metadata_version: Literal["native-v2"] = "native-v2"
    ordering: Literal["DERIVED_PARTIAL"] = "DERIVED_PARTIAL"
    missing: list[str] = Field(default_factory=list)
    training_binding: dict[str, Any] = Field(default_factory=dict)
    training_release_allowed: Literal[False] = False
    review_status: Literal["NOT_REVIEWED"] = "NOT_REVIEWED"

    @field_validator("source_record_sha256")
    @classmethod
    def normalize_hash(cls, value: str) -> str:
        return value.upper()


class TraceBundle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    manifest: TraceManifest
    events: list[TraceEvent]

    @model_validator(mode="after")
    def bind_events(self):
        seen: set[str] = set()
        for seq, event in enumerate(self.events):
            if event.seq != seq:
                raise ValueError("Trace seq must be contiguous and start at zero")
            if event.event_id in seen:
                raise ValueError("Trace event_id must be unique")
            if any(parent not in seen for parent in event.caused_by):
                raise ValueError("caused_by must reference an earlier event")
            if any(ref.file not in self.manifest.sources for ref in event.source_refs):
                raise ValueError("Trace source reference must belong to manifest.sources")
            seen.add(event.event_id)
        return self


def _pointer_value(value: Any, pointer: str) -> Any:
    if not pointer:
        return value
    for encoded in pointer[1:].split("/"):
        token = encoded.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict):
            if token not in value:
                raise ValueError(f"JSON pointer references an absent object key: {pointer}")
            value = value[token]
        elif isinstance(value, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", token):
                raise ValueError(f"JSON pointer has an invalid array index: {pointer}")
            index = int(token)
            if index >= len(value):
                raise ValueError(f"JSON pointer array index is out of range: {pointer}")
            value = value[index]
        else:
            raise ValueError(f"JSON pointer cannot traverse a scalar: {pointer}")
    return value


class _Resolver:
    """One verification operation owns its cache; no persistent trust cache."""

    def __init__(self):
        self.files: dict[Path, tuple[bytes, str]] = {}
        self.texts: dict[Path, str] = {}
        self.lines: dict[Path, list[str]] = {}
        self.documents: dict[tuple[Path, int | None], Any] = {}

    def read(self, ref: EvidenceRef) -> tuple[Path, bytes]:
        path = Path(ref.path).resolve()
        if path not in self.files:
            try:
                raw = path.read_bytes()
            except OSError as exc:
                raise ValueError(f"Cannot read trace source: {path}") from exc
            self.files[path] = raw, hashlib.sha256(raw).hexdigest().upper()
        raw, actual_hash = self.files[path]
        if actual_hash != ref.sha256.upper():
            raise ValueError(f"Trace source hash mismatch: {path}")
        return path, raw

    def resolve(self, ref: TraceRef) -> Any:
        path, raw = self.read(ref.file)
        key = (path, ref.jsonl_line)
        if key not in self.documents:
            try:
                if path not in self.texts:
                    self.texts[path] = raw.decode("utf-8-sig")
                text = self.texts[path]
                if ref.jsonl_line is not None:
                    # Physical JSONL lines are LF/CRLF, not arbitrary Unicode
                    # separators which may legally occur inside a JSON string.
                    if path not in self.lines:
                        self.lines[path] = text.split("\n")
                    lines = self.lines[path]
                    if ref.jsonl_line > len(lines):
                        raise ValueError("JSONL line is out of range")
                    text = lines[ref.jsonl_line - 1]
                self.documents[key] = json.loads(text)
            except (UnicodeError, ValueError) as exc:
                raise ValueError(f"Invalid JSON source or JSONL line: {path}, line={ref.jsonl_line}") from exc
        return _pointer_value(self.documents[key], ref.pointer)


def resolve_ref(ref: TraceRef) -> Any:
    """Verify raw file bytes, then resolve one JSON document/physical JSONL line.

    EvidenceRef.record_index is source metadata, not an implicit selector; the
    explicit pointer and jsonl_line determine the document location. This is an
    offline evidence reader, not a projection suitable for model context.
    """
    checked = TraceRef.model_validate(ref.model_dump(mode="json"))
    return _Resolver().resolve(checked)


def verify_sources(bundle: TraceBundle) -> None:
    """Verify all source hashes and referenced locations without deriving verdicts.

    The projector binds the selected native record to source_record_sha256;
    this verifier cannot infer that format-specific root from event references.
    Revalidation also catches mutated containers inside frozen Pydantic models.
    """
    checked = TraceBundle.model_validate(bundle.model_dump(mode="json"))
    resolver = _Resolver()
    for source in checked.manifest.sources:
        resolver.read(source)
    for event in checked.events:
        for ref in event.source_refs:
            resolver.resolve(ref)
