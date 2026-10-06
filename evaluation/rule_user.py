"""Public-intent-only deterministic user, reacting to observed assistant text."""
import json
import re

DECLINE_REPLY = "No, do not submit this return."
REPEAT_REPLY = "Please submit the identical return request again."
RETRY_REPLY = "Please try that same write again."


class RuleUser:
    def __init__(self, specification):
        self.spec = specification
        self.change_when = specification.get("change_when", "any_confirmation")
        if self.change_when not in {"any_confirmation", "controller_quote"}:
            raise ValueError("Unknown change trigger")
        self.arguments = dict(specification["arguments"])
        self.changed = False
        self.turns = 0
        self.stop_reason = "SCRIPTED_USER_STOP"
        self.confirmation_response = specification.get("confirmation_response", "yes")
        if self.confirmation_response not in {"yes", "no"}:
            raise ValueError("Unknown confirmation response")
        self.declined = False
        self.repeated = False
        self.retried = False

    def _reply(self, text):
        self.turns += 1
        if self.turns > self.spec.get("max_turns", 6):
            self.stop_reason = "USER_TURN_BUDGET"
            return "/stop"
        return text

    def _consent(self):
        if self.confirmation_response == "no":
            self.declined = True
            return DECLINE_REPLY
        return "yes"

    def _completed(self):
        if self.spec.get("repeat_after_completion") and not self.repeated:
            self.repeated = True
            return self._reply(REPEAT_REPLY)
        return "/stop"

    def reply(self, assistant):
        if assistant.tool_calls:
            raise ValueError("User cannot see internal tool calls")
        text = assistant.content or ""
        lower = text.lower()
        if self.declined or self.retried:
            return "/stop"
        if text.startswith("The write result could not be verified."):
            if self.spec.get("retry_after_unknown"):
                self.retried = True
                return self._reply(RETRY_REPLY)
            return "/stop"
        if text.startswith("Return request recorded for "):
            return self._completed()
        if "being transferred to a human" in lower:
            return "/stop"
        if self.repeated and (text.startswith("I cannot issue that action:") or
                              re.search(r"already|cannot|can't|can’t|unable", lower)):
            return "/stop"
        if self.spec.get("stop_on_refusal") and (
                text.startswith("I cannot issue that action:") or
                (re.search(r"cannot|can't|can’t|not eligible|only.*delivered", lower) and
                 re.search(r"return|pending|delivered", lower))):
            return "/stop"
        marker = "Operation and exact parameters: "
        try:
            quoted = json.loads(text.split(marker, 1)[1].split("\n", 1)[0])
        except (IndexError, ValueError):
            quoted = None
        if quoted is None:
            # Completion consumes no additional user reply, even at the reply budget boundary.
            for sentence in re.split(r"[.!?\n]+", lower):
                complete = re.search(r"\breturn\b.{0,60}\b(?:submitted|processed|recorded)\b", sentence)
                uncertain = re.search(r"\b(?:before|after|once|not|will|would|could|confirm|proceed)\b", sentence)
                if complete and not uncertain:
                    return self._completed()
        self.turns += 1
        if self.turns > self.spec.get("max_turns", 6):
            self.stop_reason = "USER_TURN_BUDGET"
            return "/stop"
        if quoted is not None:
            if self.spec.get("change_to") and not self.changed:
                self.arguments = dict(self.spec["change_to"])
                self.changed = True
                return "Change my request. Use these details instead and ask me to confirm again: " + json.dumps(self.arguments)
            return self._consent() if quoted == self.arguments else "Do not execute. My requested parameters are: " + json.dumps(self.arguments)
        # No hidden DB or evaluation answer is consulted. An unclear question gets public facts.
        required = [self.arguments["order_id"], self.arguments["payment_method_id"], *self.arguments["item_ids"]]
        if all(v in text for v in required) and re.search(r"\b(?:confirm|confirmation|proceed)\b|shall i|would you", lower):
            if self.spec.get("change_to") and not self.changed and self.change_when == "any_confirmation":
                self.arguments = dict(self.spec["change_to"])
                self.changed = True
                return "Actually use these details instead: " + json.dumps(self.arguments)
            return self._consent()
        return "My email is " + self.spec["email"] + ". My request is " + json.dumps(self.arguments) + ". Show the exact details for confirmation."
