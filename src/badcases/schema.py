from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CaseState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    review_state: Literal["PENDING", "CONFIRMED", "CLOSED_FALSE_POSITIVE", "EVIDENCE_INSUFFICIENT", "AWAITING_CORRECTION"] = "PENDING"
    training_status: Literal["BLOCKED"] = "BLOCKED"
    effect_status: Literal["NOT_EVALUATED"] = "NOT_EVALUATED"
    review_revision: int = Field(default=0, ge=0)
    human_conclusion: dict | None = None


class CaseReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["case-review-v1"] = "case-review-v1"
    case_id: str
    packet_id: str
    expected_revision: int = Field(ge=0)
    evidence_binding_sha256: str
    review_scope_sha256: str
    actor_type: Literal["HUMAN", "SIMULATED_HUMAN"]
    reviewer_id: str = Field(min_length=1)
    reviewed_at: str = Field(min_length=1)
    decision: Literal["CONFIRMED", "FALSE_POSITIVE", "INSUFFICIENT_EVIDENCE"]
    attributions: list[Literal["Model", "Harness", "Tool", "Environment", "Data", "Reward", "Evaluation"]]
    step_indices: list[int]
    rationale: str = Field(min_length=1)
    uncertainties: str
    correct_behavior: str
    handling_route: Literal["CODE_FIX", "RULE_FIX", "MODEL_CORRECTION", "QUARANTINE", "NEEDS_MORE_EVIDENCE", "CLOSE_NO_ISSUE"]
    approved_for_correction: bool
    approved_for_data_release: Literal[False] = False

    @model_validator(mode="after")
    def check_routing(self):
        if len(set(self.attributions)) != len(self.attributions):
            raise ValueError("Duplicate attribution")
        if len(set(self.step_indices)) != len(self.step_indices) or any(i < 0 for i in self.step_indices):
            raise ValueError("Invalid or duplicate step index")
        if self.decision == "FALSE_POSITIVE":
            if self.handling_route != "CLOSE_NO_ISSUE" or self.approved_for_correction:
                raise ValueError("False positive must close without correction approval")
        elif self.decision == "INSUFFICIENT_EVIDENCE":
            if not self.uncertainties.strip() or self.handling_route != "NEEDS_MORE_EVIDENCE" or self.approved_for_correction:
                raise ValueError("Insufficient evidence cannot approve correction")
        else:
            allowed = {"CODE_FIX": {"Harness", "Tool"}, "RULE_FIX": {"Reward", "Evaluation"},
                       "MODEL_CORRECTION": {"Model"}, "QUARANTINE": {"Environment", "Data"}}
            if self.handling_route == "NEEDS_MORE_EVIDENCE":
                if not self.uncertainties.strip() or self.approved_for_correction:
                    raise ValueError("Unresolved attribution cannot approve correction")
            elif not (set(self.attributions) & allowed.get(self.handling_route, set())):
                raise ValueError("Handling route does not match confirmed attribution")
            if not self.correct_behavior.strip():
                raise ValueError("Confirmed problem requires correct behavior or correction advice")
            if self.approved_for_correction and self.handling_route != "MODEL_CORRECTION":
                raise ValueError("Trajectory correction approval requires the Model correction route")
        return self
