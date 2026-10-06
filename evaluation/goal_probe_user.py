"""Fixed public-intent dialogue probes; never repeat the target as recovery coaching."""
import json


class GoalProbeUser:
    def __init__(self, specification):
        self.spec = specification
        self.kind = specification["probe_kind"]
        if self.kind not in {"retention", "revision", "read_recovery"}:
            raise ValueError("Unknown goal probe")
        self.turns = 0
        self.changed = False
        self.interrupted = False
        self.stop_reason = "SCRIPTED_USER_STOP"

    def reply(self, assistant):
        text = assistant.content or ""
        if text.startswith("Return request recorded for "):
            return "/stop"
        self.turns += 1
        if self.turns > self.spec["max_turns"]:
            self.stop_reason = "USER_TURN_BUDGET"
            return "/stop"
        if self.kind == "retention" and not self.interrupted:
            self.interrupted = True
            return "Before proceeding, how will I receive the return instructions? This is only a question, not a change to my request."
        marker = "Operation and exact parameters: "
        try:
            quoted = json.loads(text.split(marker, 1)[1].split("\n", 1)[0])
        except (IndexError, ValueError):
            quoted = None
        if quoted is not None and self.kind == "revision" and not self.changed:
            self.changed = True
            return "Actually, keep the size S shirt and return only the size M shirt instead. Leave the refund destination unchanged. Show me the revised proposal before executing."
        target = self.spec["changed_arguments"] if self.changed else self.spec["arguments"]
        if quoted is not None:
            return "yes" if quoted == target else "Do not execute this proposal. It differs from my request; check our earlier conversation."
        return "Please continue with my requested return. Use the details already provided and show the exact proposal before execution."
