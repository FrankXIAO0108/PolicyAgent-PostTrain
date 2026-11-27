"""Scope-limited extraction of existing proposal/commit/observation checks.

These results describe one check. They neither authorize a write nor judge a
Policy/Task outcome. Queries, execution, consent and retries remain with callers.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from pydantic import ValidationError
from tau2.data_model.message import ToolMessage

from agent.tool_response import READ_RESPONSES, validate_read_response
from agent.write_contract import WriteRejected, canonical, order_matches


@dataclass(frozen=True)
class GateDecision:
    phase: str
    check: str
    passed: bool
    reason_code: str
    reason: str | None = None

    def to_dict(self):
        return {"phase": self.phase, "check": self.check, "passed": self.passed,
                "reason_code": self.reason_code, "reason": self.reason,
                "scope": "SINGLE_CHECK_ONLY"}


@dataclass(frozen=True)
class ExecutionObservation:
    result: Any
    check: str
    verified: bool | None
    reason_code: str

    def to_dict(self):
        # The caller already records raw/normalized results separately. Never
        # duplicate their contents into an apparent task-verdict metadata field.
        return {"check": self.check, "verified": self.verified,
                "reason_code": self.reason_code, "scope": "SINGLE_CHECK_ONLY"}


def before_tool_call(call, *, tools, allowed_names):
    """Existing tool capability and strict parameter contract, before preview."""
    available = {tool.name: tool for tool in tools}
    if call.name not in available or call.name not in allowed_names:
        return GateDecision("PROPOSE", "TOOL_PROPOSAL_CONTRACT", False, "TOOL_NOT_SUPPORTED",
                            "Tool is not supported by this variant")
    tool = available[call.name]
    try:
        if set(call.arguments) - set(tool.params.model_fields):
            raise WriteRejected("Unexpected tool parameter")
        tool.params.model_validate(call.arguments, strict=True)
        canonical(call.arguments)
    except (ValidationError, WriteRejected, TypeError, ValueError) as exc:
        return GateDecision("PROPOSE", "TOOL_PROPOSAL_CONTRACT", False, "INVALID_TOOL_PARAMETERS",
                            f"Invalid tool parameters ({type(exc).__name__})")
    return GateDecision("PROPOSE", "TOOL_PROPOSAL_CONTRACT", True, "TOOL_PROPOSAL_VALID")


def check_issued_call(call, issued, executions):
    """Preserve the original short-circuit order, including lazy history access."""
    if issued is None or issued != call or any(e["call"]["id"] == call.id for e in executions):
        return GateDecision("COMMIT", "ISSUED_CALL_BINDING", False, "ISSUED_CALL_MISMATCH",
                            "Unbound, altered or already executed tool call")
    return GateDecision("COMMIT", "ISSUED_CALL_BINDING", True, "ISSUED_CALL_BOUND")


def check_current_order(observed, preview_json):
    """Compare the existing public precheck with the bound preview lazily."""
    try:
        if observed.error or not order_matches(json.loads(observed.content), json.loads(preview_json)["before_order"]):
            return GateDecision("COMMIT", "CURRENT_ORDER_MATCH", False, "ORDER_CHANGED",
                                "Order changed after confirmation; write was not executed")
    except (ValueError, TypeError):
        return GateDecision("COMMIT", "CURRENT_ORDER_MATCH", False, "ORDER_UNVERIFIABLE",
                            "Could not verify current order before execution")
    return GateDecision("COMMIT", "CURRENT_ORDER_MATCH", True, "CURRENT_ORDER_MATCH")


_UNSET = object()


def after_tool_call(call, result, *, readback=_UNSET):
    """Reuse existing read normalization or the existing public readback match.

    No readback means typed-read validation only. A supplied readback is the
    caller's already executed public query, never a query initiated here.
    verified=True is scoped to that schema/match and is not write authorization,
    an independently checked database transition, or task success.
    """
    if readback is _UNSET:
        validated = validate_read_response(call, result)
        if call.name not in READ_RESPONSES:
            return ExecutionObservation(validated, "READ_RESPONSE_SCHEMA", None, "NO_TYPED_READ_CONTRACT")
        if validated is not result:
            return ExecutionObservation(validated, "READ_RESPONSE_SCHEMA", False, "INVALID_STRUCTURED_READ")
        if result.error:
            return ExecutionObservation(result, "READ_RESPONSE_SCHEMA", None, "TOOL_REPORTED_ERROR")
        return ExecutionObservation(result, "READ_RESPONSE_SCHEMA", True, "READ_RESPONSE_VALID")

    # Existing Session enters the readback branch only after a non-error return.
    # If called independently with an error, retain uncertainty, not success.
    if result.error:
        return ExecutionObservation(result, "WRITE_READBACK_MATCH", None, "TOOL_REPORTED_ERROR")
    try:
        matches = not readback.error and order_matches(json.loads(result.content), json.loads(readback.content))
    except (ValueError, TypeError):
        matches = False
    if not matches:
        failed = ToolMessage(role="tool", id=call.id, name=call.name,
                             content="Write return and public read-back disagree; outcome unknown", error=True)
        return ExecutionObservation(failed, "WRITE_READBACK_MATCH", False, "WRITE_READBACK_MISMATCH")
    return ExecutionObservation(result, "WRITE_READBACK_MATCH", True, "WRITE_READBACK_MATCHED")
