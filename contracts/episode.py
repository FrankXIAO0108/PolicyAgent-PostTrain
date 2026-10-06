"""Evidence contract, deliberately separate from policy, reward and human verdicts."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from contracts.json_io import canonical_json_sha256


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    path: str
    sha256: str = Field(pattern=r"^[A-Fa-f0-9]{64}$")
    role: str
    record_index: int | None = Field(default=None, ge=0)

    @field_validator("sha256")
    @classmethod
    def normalize_hash(cls, value):
        return value.upper()


class CandidateFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    code: str
    step_indices: list[int] = Field(default_factory=list)
    controller_event_index: int | None = None
    detail: str
    proposed_attribution: Literal["UNDETERMINED"] = "UNDETERMINED"
    detector_version: Literal["candidate-discovery-v1"] = "candidate-discovery-v1"


class EpisodeEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["episode-evidence-v1"] = "episode-evidence-v1"
    source_format: Literal["tau2", "rollout", "stateful"]
    run_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    identity_origin: Literal["NATIVE", "DERIVED"]
    dataset_id: str = "UNKNOWN"
    usage_role: Literal["TRAIN", "DEVELOPMENT", "UNKNOWN"] = "UNKNOWN"
    source_split: Literal["TRAIN", "TEST", "UNKNOWN"] = "UNKNOWN"
    lineage_sha256: str | None = None
    record_sha256: str = Field(pattern=r"^[A-Fa-f0-9]{64}$")
    source_refs: list[EvidenceRef]
    versions: dict[str, Any] = Field(default_factory=dict)
    guard_mode: Literal["OFF", "AUDIT", "ENFORCE", "UNKNOWN"] = "UNKNOWN"
    messages: list[dict[str, Any]]
    raw_record: dict[str, Any]
    model_view: dict[str, Any] | None = None
    business_state: dict[str, Any] = Field(default_factory=dict)
    environment_view: dict[str, Any] | None = None
    controller_events: list[dict[str, Any]] = Field(default_factory=list)
    training_binding: dict[str, Any] = Field(default_factory=dict)
    completion: dict[str, Any] = Field(default_factory=dict)
    outcome_reward: float | None = None
    findings: list[CandidateFinding]

    @field_validator("record_sha256")
    @classmethod
    def normalize_hash(cls, value):
        return value.upper()

    @model_validator(mode="after")
    def bind_evidence(self):
        if canonical_json_sha256(self.raw_record) != self.record_sha256.upper():
            raise ValueError("Raw record hash mismatch")
        if canonical_json_sha256(self.messages) != canonical_json_sha256(self.raw_record.get("messages")):
            raise ValueError("Message view differs from the raw trajectory")
        if not self.source_refs or not any(r.role == "RAW" for r in self.source_refs):
            raise ValueError("A raw source reference is required")
        if not self.findings:
            raise ValueError("Candidate or control finding is required")
        if any(i < 0 or i >= len(self.messages) for f in self.findings for i in f.step_indices):
            raise ValueError("Finding references an absent message")
        if any(f.controller_event_index is not None and
               not 0 <= f.controller_event_index < len(self.controller_events) for f in self.findings):
            raise ValueError("Finding references an absent controller event")
        return self

    @property
    def origin_key(self) -> str:
        return canonical_json_sha256([self.source_format, self.run_id, self.episode_id, self.task_id])

    @property
    def case_id(self) -> str:
        return "case-" + canonical_json_sha256([self.origin_key, self.record_sha256]).lower()

    @property
    def binding_sha256(self) -> str:
        # Locations may change; source identities, versions and lineage may not.
        value = self.model_dump(mode="json", exclude={"source_refs", "findings"})
        return canonical_json_sha256(value)

    @property
    def cluster_id(self) -> str:
        # A syntactic search aid; neither semantic equivalence nor shared approval.
        return "cluster-" + canonical_json_sha256(sorted({f.code for f in self.findings})).lower()
