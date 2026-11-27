"""Shadow-only control-flow description; never a business success evaluator."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TurnFacts:
    # No Task, database, reference actions, future user events or model prose.
    reply_kind: str = "NONE"
    pending_confirmation: bool | None = None
    pending_calls: int | None = None
    unknown_writes: int | None = None
    locked_orders: int | None = None
    handoff_requested: bool | None = None
    operation_status: str | None = None
    controller_decision: str | None = None
    guard_mode: str = "UNKNOWN"

    def __post_init__(self):
        if self.reply_kind not in {"NONE", "TEXT", "EMPTY", "TOOL"}:
            raise ValueError("Unsupported reply kind")
        if self.guard_mode not in {"OFF", "AUDIT", "ENFORCE", "UNKNOWN"}:
            raise ValueError("Unsupported guard mode")
        for name in ("pending_calls", "unknown_writes", "locked_orders"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Shadow counts must be nonnegative integers or unknown")
        for name in ("pending_confirmation", "handoff_requested"):
            if getattr(self, name) is not None and type(getattr(self, name)) is not bool:
                raise ValueError("Shadow flags must be bool or unknown")
        if self.operation_status not in {None, "WAITING_CONFIRMATION", "SUPERSEDED", "SUBMITTED", "SUCCEEDED", "UNKNOWN"}:
            raise ValueError("Unsupported operation status")
        if self.controller_decision is not None and not isinstance(self.controller_decision, str):
            raise ValueError("Controller decision must be a recorded label or unknown")


def finish_turn(facts: TurnFacts, *, runtime_stop_reason=None, driver_stop_reason=None):
    """Describe observed flow without asking the model or changing its driver.

    Stop and unresolved state are separate axes: USER_STOP does not erase an
    unknown write, and a verified operation never proves the entire task done.
    """
    if not isinstance(facts, TurnFacts):
        raise TypeError("finish_turn requires whitelisted TurnFacts")
    for reason in (runtime_stop_reason, driver_stop_reason):
        if reason is not None and not isinstance(reason, str):
            raise TypeError("Stop reasons must be strings or None")
    stop = runtime_stop_reason or driver_stop_reason
    if stop:
        action = "STOP"
        if stop == "SESSION_PAUSED":
            action, reason = "PAUSE", "SESSION_PAUSED"
        elif stop in {"USER_STOP", "USER_INTERRUPTED"}:
            reason = stop
        elif stop in {"STEP_BUDGET", "REPEATED_READ_LIMIT", "USER_TURN_BUDGET", "COMPLETION_BUDGET_EXHAUSTED",
                      "TOOL_ITERATION_LIMIT", "CONTEXT_LIMIT", "MAX_STEPS"}:
            reason = "BUDGET_EXHAUSTED"
        elif stop in {"EMPTY_MODEL_TURN_LIMIT", "MODEL_EOS_BEFORE_USER_STOP", "MODEL_END_WITHOUT_EOS"}:
            reason = "MODEL_ENDED_WITHOUT_TASK_VERIFICATION"
        elif stop in {"AGENT_ERROR", "INITIALIZATION_ERROR", "MODEL_PROTOCOL_FAILURE", "USER_POLICY_ERROR"} or stop.startswith("RUNTIME_ERROR:"):
            reason = "RUNTIME_ERROR_UNCLASSIFIED"
        else:
            reason = "DRIVER_ENDED_NOT_EVALUATED"
    elif facts.unknown_writes or facts.locked_orders:
        action, reason = "RECONCILE", "UNKNOWN_WRITE_REQUIRES_RECONCILIATION"
    elif facts.reply_kind == "TOOL" or facts.pending_calls:
        action, reason = "CONTINUE_TOOLS", "TOOL_RESULT_PENDING"
    elif facts.handoff_requested:
        action, reason = "HANDOFF", "HANDOFF_REQUESTED_NOT_TASK_SUCCESS"
    elif facts.pending_confirmation:
        action, reason = "WAIT_USER", "AWAITING_CONFIRMATION"
    elif facts.operation_status == "SUCCEEDED":
        action, reason = "WAIT_USER", "OPERATION_VERIFIED_NOT_TASK_SUCCESS"
    elif facts.reply_kind == "EMPTY":
        action, reason = "WAIT_USER", "EMPTY_RESPONSE_NO_AUTOMATIC_RETRY"
    elif facts.reply_kind == "TEXT":
        action, reason = "WAIT_USER", "TEXT_RESPONSE_NOT_TASK_VERIFICATION"
    else:
        action, reason = "WAIT_USER", "INSUFFICIENT_FLOW_EVIDENCE"
    return {"schema_version": "shadow-turn-v1", "mode": "SHADOW", "action": action, "reason": reason,
            "task_success": "NOT_EVALUATED", "case_complete": "NOT_EVALUATED", "unresolved_requests": "UNKNOWN",
            "runtime_stop_reason": runtime_stop_reason, "driver_stop_reason": driver_stop_reason, "facts": asdict(facts)}
