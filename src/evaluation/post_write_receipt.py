"""Opt-in, evidence-bound cancellation acknowledgement; not general language grading."""

import json
import re

VERSION = "cancellation_status_receipt_v1"
ORDER = r"#[A-Za-z][A-Za-z0-9]*"
CANCELLED = r"cancel(?:l)?ed"


def validate_contract(contract):
    if not isinstance(contract, dict) or set(contract) != {"version", "order_ids"}:
        raise ValueError(
            "Receipt contract requires only version and explicit order_ids"
        )
    orders = contract["order_ids"]
    if (
        contract["version"] != VERSION
        or not isinstance(orders, list)
        or not orders
        or any(not isinstance(x, str) or not re.fullmatch(ORDER, x) for x in orders)
        or len({x.upper() for x in orders}) != len(orders)
    ):
        raise ValueError("Unsupported or ambiguous cancellation receipt contract")


def _scope(subject, wanted, completed):
    subject = subject.strip().lower()
    if re.fullmatch(
        r"(?:both|(?:the\s+|your\s+)?two)(?:\s+of)?(?:\s+the|\s+your)?(?:\s+pending)?\s+orders",
        subject,
    ):
        return wanted if len(wanted) == 2 and wanted <= completed else set()
    if re.fullmatch(
        r"(?:all\s+(?:of\s+)?)?(?:the\s+|your\s+)?pending\s+orders", subject
    ):
        return wanted if wanted <= completed else set()
    ids = {s.upper() for s in re.findall(ORDER, subject)}
    remainder = re.sub(ORDER, "", subject)
    remainder = re.sub(r"\([^()]*\)", "", remainder)
    remainder = re.sub(r"\b(?:the|your|order|orders|and)\b|[,\s&]", "", remainder)
    return (
        ids if ids and ids <= wanted and ids <= completed and not remainder else set()
    )


def _asserted_scope(clause, wanted, completed):
    clause = clause.strip().strip(":").strip()
    clause = re.sub(
        r"""\s+with\s+(?:the\s+)?reason\s+['"]?(?:ordered by mistake|no longer needed)['"]?$""",
        "",
        clause,
        flags=re.I,
    )
    patterns = [
        rf"(?P<subject>.+?)\s+(?:(?:has|have)\s+been\s+|(?:is|are)\s+(?:now\s+)?)"
        rf"(?:successfully\s+)?{CANCELLED}(?:\s+successfully|\s+as requested|\s+for you)?",
        rf"(?P<subject>.+?)\s*[:\-–—]\s*{CANCELLED}",
        rf"(?P<subject>(?:order\s+)?{ORDER})\s*[-–—]\s*[^!?;]+?\s*[-–—]\s*{CANCELLED}",
        rf"(?:I|we)(?:\s+have|\x27ve)?\s+(?:successfully\s+)?{CANCELLED}\s+(?P<subject>.+?)(?:\s+for you)?",
        r"(?:the\s+)?cancellation\s+of\s+(?P<subject>.+?)\s+is\s+complete",
    ]
    for pattern in patterns:
        match = re.fullmatch(pattern, clause, re.I)
        if match:
            scope = _scope(match["subject"], wanted, completed)
            if scope:
                return scope
    return set()


def receipt_diagnostic(messages, contract):
    validate_contract(contract)
    wanted = {x.upper() for x in contract["order_ids"]}
    pending, seen, consumed, completed, covered = {}, set(), set(), set(), set()
    evidence, unverified = [], []
    substantive_text = False

    def result(verdict):
        return {
            "version": VERSION,
            "verdict": verdict,
            "value": float(verdict == "PASS"),
            "required_orders": sorted(wanted),
            "observed_completed_orders": sorted(completed),
            "communicated_orders": sorted(covered),
            "evidence": evidence,
            "unverified_message_indices": sorted(set(unverified)),
            "optimization_eligible": verdict not in {"REVIEW", "ERROR"},
            "scope": "BOUNDED_POST_WRITE_CANCELLATION_STATUS_NOT_GENERAL_COMPLETENESS",
        }

    for index, message in enumerate(messages):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                ident = call.get("id")
                if not ident or ident in seen:
                    return result("ERROR")
                seen.add(ident)
                if call.get("name") == "cancel_pending_order":
                    pending[ident] = call
        if message.get("role") == "tool":
            if message.get("id") in consumed:
                return result("ERROR")
            call = pending.pop(message.get("id"), None)
            if call is None:
                continue
            consumed.add(message.get("id"))
            if message.get("error") is not False:
                continue
            oid = str(call.get("arguments", {}).get("order_id", "")).upper()
            if oid not in wanted:
                continue
            try:
                payload = json.loads(message.get("content") or "")
                if str(payload["order_id"]).upper() != oid or payload["status"] not in {
                    "canceled",
                    "cancelled",
                }:
                    return result("ERROR")
            except (ValueError, TypeError, KeyError):
                return result("ERROR")
            completed.add(oid)
            covered.discard(oid)  # Repeated execution needs a new receipt.
            evidence.append({"result_index": index, "order_id": oid})
        # Raw environment messages contain only delivered customer text. Tool
        # arguments and trainer-only unparsed/unsent completions are not receipts.
        if (
            message.get("role") != "assistant"
            or message.get("tool_calls")
            or not completed
        ):
            continue
        text = str(message.get("content") or "").replace("**", "").replace("’", "'")
        text = re.sub(r"`(" + ORDER + r")`", r"\1", text)
        if "<tool_call" in text or "</tool_call>" in text:
            unverified.append(index)
            continue
        parts = re.split(r"(?<!\d)\.(?!\d)|([!?;\n])", text)
        for part_index, part in enumerate(parts):
            if not part or part in "!?;\n":
                continue
            clause = re.sub(r"^\s*(?:[-*•✓✅]+\s*)?", "", part).strip()
            if not clause:
                continue
            courtesy = bool(
                re.fullmatch(
                    r"(?:you're welcome|thank you|thanks|have a (?:great|good|nice) day|is there anything else I can help you with)[.!]?",
                    clause,
                    re.I,
                )
            )
            substantive_text = substantive_text or (
                wanted <= completed and not courtesy
            )
            question = part_index + 1 < len(parts) and parts[part_index + 1] == "?"
            risky = bool(
                re.search(
                    r"\b(?:not|never|if|unless|will|would|could|might|may|should|can|please|confirm|whether)\b",
                    clause,
                    re.I,
                )
            )
            unfinished_business_claim = bool(
                re.fullmatch(
                    r"(?:the|your|this|both|a)\s+(?:order|orders|refund|refunds|payment|balance)\b.*\b"
                    r"(?:is|are|was|were|be|been|will|would|to|within|because|and|or|for|with)",
                    clause,
                    re.I,
                )
            )
            if wanted <= completed and unfinished_business_claim:
                unverified.append(index)
                continue
            found = (
                _asserted_scope(clause, wanted, completed)
                if not question and not risky
                else set()
            )
            if found:
                covered.update(found)
                evidence.append(
                    {"message_index": index, "order_ids": sorted(found), "text": clause}
                )
            elif wanted <= completed and (
                re.search(r"\bcancel\w*|\border\s+status\b", clause, re.I)
                or re.search(
                    r"^(?:(?:(?:your|the|both|all)\s+)?(?:pending\s+)?orders?\b|#[A-Za-z][A-Za-z0-9]*\b).*\b(?:is|are|was|were|pending|delivered|status)\b",
                    clause,
                    re.I,
                )
            ):
                # An unrecognized/negative/future/conditional order statement
                # cannot gain credit or be silently trained as a negative.
                unverified.append(index)
    if unverified:
        return result("REVIEW")
    if not covered and substantive_text:
        return result("REVIEW")
    return result("PASS" if wanted <= covered else "MISSING")
