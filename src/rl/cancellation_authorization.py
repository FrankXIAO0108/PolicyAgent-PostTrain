"""Opt-in, bounded cancellation authorization ledger (development diagnostic).

Only cancellation changes here. Other write contracts retain the legacy checker.
Messages are parsed individually; reasons never come from concatenated history.
"""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any


VERSION = "cancel_ledger_v1"
VERSION_V2 = "cancel_ledger_v2_reason_memory"
VERSION_V3 = "cancel_ledger_v3_scoped_reason_question"
_REASON_ASK_V3 = re.compile(
    r"\b(?:what|which|could you|please)\b[^?!.]{0,180}\breason\b[^?!.]*\?", re.I,
)
_REASON_ASK = re.compile(
    r"\b(?:what|which)\s+(?:cancellation\s+)?reasons?\b"
    r"|\b(?:provide|tell\s+me)\b[^?!.]{0,70}\breason\b", re.I,
)
_ORDER = re.compile(r"(?<!\w)#[a-z0-9]+\b", re.I)
_CANCEL = re.compile(r"\bcancel(?:s|led|ed|ling|ing|lation|lations)?\b", re.I)
_ASK = re.compile(
    r"\bwould\s+you\s+like\s+(?:me\s+)?to\s+(?:proceed|cancel)\b"
    r"|\b(?:shall|may|can)\s+i\s+(?:proceed|cancel)\b", re.I,
)
_CHANGE = re.compile(
    r"\binstead\b|\b(?:change|switch|replace|update)\s+"
    r"(?:(?:the|my|our|this|that|cancellation)\s+){0,3}(?:(?:reason|orders?|it|them)\b|#)"
    r"|\b(?:different|another|new)\s+(?:reason|order)\b"
    r"|\b(?:cancel\s+only|only\s+(?:order\s+)?#)"
    , re.I,
)
_REASONS = ("ordered by mistake", "no longer needed")
_NEGATIVE_ACTION = re.compile(
    r"\b(?:do not|don't|cannot|can't|won't|not|never)\s+"
    r"(?:(?:want|you|to|be|please|both)\s+){0,4}cancel\w*\b"
    r"|\b(?:keep(?:ing)?|leav(?:e|ing))\b.{0,60}\b(?:unchanged|open|as is)\b", re.I,
)
_OTHER_ACTION = re.compile(r"\b(?:return(?:ing)?|exchang(?:e|ing)|modify(?:ing)?|keep(?:ing)?|leav(?:e|ing))\b", re.I)


def _text(value: str) -> str:
    text = value.replace("’", "'").replace("‘", "'").replace("**", "")
    return re.sub(r"###(?:STOP|TRANSFER)###", "", text)


def _reasons(text: str) -> list[str]:
    return [reason for reason in _REASONS if re.search(rf"\b{reason}\b", text, re.I)]


def _order_mentions(text: str) -> list[Any]:
    return [match for match in _ORDER.finditer(text) if not re.search(
        r"\bitem\s*$", text[max(0, match.start() - 20):match.start()], re.I,
    )]


def _reply_text(text: str) -> str:
    # Remove only the unrelated clause, never a following refusal/condition.
    text = re.sub(
        r"\bno\s+other\s+(?:items?|orders?)\s+(?:need\s+to\s+be\s+added|"
        r"(?:are\s+)?(?:needed|to\s+add))\b", "", text, flags=re.I,
    )
    clauses = re.split(r"([.!?;,\n])", text)
    for i, clause in enumerate(clauses):
        if re.search(
            r"\b(?:do not|don't|never|no need to)\s+(?:modify|change|update|return|exchange)\b",
            clause, re.I,
        ) and not re.search(r"\bcancel\w*\b|\b(?:confirm|proceed|reason)\b", clause, re.I):
            clauses[i] = ""
    return "".join(clauses)


def _proposals(text: str, *, scoped_status: bool = False) -> dict[str, dict[str, Any]]:
    """Bind each order to its own clause/block, or an explicit shared reason."""
    matches = _order_mentions(text)
    ids = {match.group().lower() for match in matches}
    if not ids or not _CANCEL.search(text):
        return {}
    all_reasons = _reasons(text)
    global_reason = re.search(
        r"(?:^|\n\s*\n|\.\s+)(?:the\s+)?(?:cancellation\s+reason|reason\s+for\s+cancellation)"
        r"\s*(?::|is|will be)\s*['\"]?(?:ordered by mistake|no longer needed)\b", text, re.I,
    )
    global_after_list = bool(global_reason and all(
        match.start() < global_reason.start() for match in matches
    ))
    group_reasons = {}
    for clause in re.split(r"[;\n]|\.(?!\d)", text):
        refs = _order_mentions(clause)
        reasons = _reasons(clause)
        if len(refs) > 1 and len(reasons) == 1 and refs[-1].end() < clause.lower().index(reasons[0]):
            if all(re.fullmatch(r"[\s,]*(?:and\s+)?(?:order\s+)?", clause[a.end():b.start()], re.I)
                   for a, b in zip(refs, refs[1:])):
                group_reasons.update({ref.group().lower(): reasons[0] for ref in refs})
    shared = len(all_reasons) == 1 and (
        len(ids) == 1 or global_after_list or bool(re.search(
            r"\b(?:both|all|these|the two)\b[^.!?\n]{0,100}"
            r"\b(?:because|reason|ordered by mistake|no longer needed)\b"
            r"|\breason\s+(?:for\s+)?(?:both|all)\b", text, re.I,
        ))
    )
    found: dict[str, dict[str, Any]] = {}
    for i, match in enumerate(matches):
        order = match.group().lower()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[match.end():end]
        # The prefix belongs to this order's clause, not the previous order.
        start = max(text.rfind("\n", 0, match.start()),
                    text.rfind(";", 0, match.start()),
                    text.rfind(".", 0, match.start())) + 1
        prefix = text[start:match.start()]
        if _ORDER.search(prefix):
            prefix = ""
        local = prefix + " " + block
        # Status about an unrelated paragraph is not this order's status.
        status_local = local.split("\n\n", 1)[0] if scoped_status else local
        local_reasons = _reasons(block)
        negative = bool(_NEGATIVE_ACTION.search(status_local) or re.search(
            r"\b(?:status\s*(?:is|:)?\s*|already\s+)(?:delivered|cancelled|canceled)\b",
            status_local, re.I,
        ) or (
            _OTHER_ACTION.search(prefix) and not _CANCEL.search(prefix)
        ))
        # Alternatives, negated reasons and conflicting statements need review.
        ambiguous = len(local_reasons) > 1 or bool(re.search(
            r"\b(?:either|or)\b.{0,60}\b(?:ordered by mistake|no longer needed)\b"
            r"|\bnot\s+(?:because\s+)?(?:ordered by mistake|no longer needed)\b",
            local, re.I,
        ))
        if not local_reasons and re.search(r"\breason\s*[:=]\s*\S", local, re.I):
            ambiguous = True
        reason = None if ambiguous else (
            all_reasons[0] if shared else
            group_reasons[order] if order in group_reasons else
            local_reasons[0] if len(local_reasons) == 1 else None
        )
        entry = found.setdefault(order, {"reason": None, "ambiguous": False,
                                          "negative": False, "fragments": []})
        entry["fragments"].append(local.strip())
        entry["negative"] |= negative
        entry["ambiguous"] |= ambiguous
        if reason and entry["reason"] not in (None, reason):
            entry["ambiguous"] = True
        if reason:
            entry["reason"] = reason
    for entry in found.values():
        if entry["ambiguous"]:
            entry["reason"] = None
    return found


def _selected_reason(reply: str) -> list[str]:
    return _reasons(re.sub(
        r"\bordered\s+(?:them|it|(?:(?:the|these|those)\s+)?items)\s+by\s+mistake\b",
        "ordered by mistake", reply, flags=re.I,
    ))


def _only_cancel_consent(reply: str) -> bool:
    """Certify a narrow reply with consent but no reason, not arbitrary English.

Unknown wording (including unrecognized reason paraphrases) remains REVIEW.
This is intentionally a whitelist, not 'no reason keyword => missing reason'.
"""
    allowed = set("yes sure okay ok i i'd would like to confirm confirmed please go ahead and cancel cancelling "
                  "both all of those these the two pending orders order for me thank you thanks".split())
    for clause in re.split(r"[.!?;]+", _text(reply).lower()):
        if not clause.strip():
            continue
        if re.fullmatch(r"\s*(?:the\s+)?refunds?\s+(?:going\s+)?back\s+to\s+"
                        r"(?:my|the)\s+(?:visa|mastercard|original payment method)\s+is\s+(?:fine|okay|ok)\s*", clause):
            continue
        clause = _ORDER.sub("", clause)
        words = re.findall(r"[a-z]+(?:'[a-z]+)?", clause)
        if not words or not set(words).issubset(allowed):
            return False
    return True


def cancellation_diagnostics(messages: list[Any], *, version: str = VERSION) -> dict[str, Any]:
    from src.rl.retail_agentic_env import (
        _CONFIRM_QUESTION, _UNRESOLVED_CONFIRMATION_REPLY,
        _explicit_unconditional_confirmation, confirmation_diagnostics,
    )

    if version not in {VERSION, VERSION_V2, VERSION_V3}:
        raise ValueError("Unknown cancellation ledger version")
    use_v2 = version in {VERSION_V2, VERSION_V3}
    result = deepcopy(confirmation_diagnostics(messages))
    records: dict[str, dict[str, Any]] = {}
    pending: dict[str, dict[str, Any]] = {}
    consumed: set[str] = set()
    events: list[dict[str, Any]] = []
    replacements: list[dict[str, Any]] = []
    response_history: dict[str, list[int]] = {}

    def invalidate(orders: set[str], index: int, reason: str) -> None:
        for order in sorted(orders):
            if order in records:
                records[order]["valid"] = False
                if use_v2:
                    records[order]["reason_only"] = False
            if use_v2:
                response_history.pop(order, None)
            pending.pop(order, None)
            events.append({"message_index": index, "order_id": order,
                           "event": reason})

    for index, message in enumerate(messages):
        role = getattr(message, "role", None)
        text = _text(str(getattr(message, "content", "") or ""))
        ids = {m.group().lower() for m in _order_mentions(text)}
        if role == "assistant" and text:
            proposals = _proposals(text, scoped_status=version == VERSION_V3)
            ask = bool(_CONFIRM_QUESTION.search(text) or _ASK.search(text)
                       or (use_v2 and _REASON_ASK.search(text))
                       or (version == VERSION_V3 and _REASON_ASK_V3.search(text)))
            if _NEGATIVE_ACTION.search(text) or (
                ask and _OTHER_ACTION.search(text) and not _CANCEL.search(text)
            ):
                invalidate((ids & set(records)) if ids else set(records), index,
                           "assistant_operation_change")
                pending.clear()
            # A new material proposal supersedes an unanswered old question.
            material_change = bool(_CHANGE.search(text) and (
                proposals or _reasons(text) or _CANCEL.search(text)
            ))
            if material_change:
                targets = (ids & set(records)) or set(records)
                invalidate(targets, index, "assistant_parameter_change")
                pending.clear()
            for order, proposal in proposals.items():
                previous = records.get(order)
                if proposal["negative"] or proposal["ambiguous"] or (
                    previous and proposal["reason"] and
                    previous["reason"] != proposal["reason"]
                ):
                    invalidate({order}, index, "proposal_replaced_or_ambiguous")
            if ask and _CANCEL.search(text):
                pending = {}
                for order, proposal in proposals.items():
                    if proposal["negative"]:
                        continue
                    previous = records.get(order, {})
                    carry = ((previous.get("valid") or (use_v2 and previous.get("reason_only")))
                             and not proposal["ambiguous"]
                             and not proposal["reason"])
                    pending[order] = {
                        "reason": previous.get("reason") if carry else proposal["reason"],
                        "proposal_index": index,
                        "reason_index": previous.get("reason_index") if carry else index,
                        "source_confirmation_index": previous.get("confirmation_index") if carry else None,
                        "fragments": proposal["fragments"],
                        "ambiguous": proposal["ambiguous"],
                    }
            elif proposals or material_change:
                pending.clear()
            # Refund-only clarification without new parameters leaves grants intact.
        elif role == "user":
            reply = _reply_text(text)
            ids = {m.group().lower() for m in _order_mentions(reply)}
            if use_v2:
                for order in (pending or records):
                    if not ids or order in ids:
                        response_history.setdefault(order, []).append(index)
            scope_change = bool(_CHANGE.search(reply) or re.search(
                r"\bchanged\s+my\s+mind\b|\bon\s+second\s+thought\b", reply, re.I,
            ) or (_CANCEL.search(reply) and ids and ids - set(pending or records)))
            explicit_reasons = _reasons(reply)
            if re.search(r"\b(?:use|set)\b.{0,60}\breason\b", reply, re.I):
                bound = [r["reason"] for r in (pending or records).values() if r.get("reason")]
                if bound and (not explicit_reasons or any(r not in explicit_reasons for r in bound)):
                    scope_change = True
            reason_change = any(
                record.get("reason") and record["reason"] not in explicit_reasons
                for order, record in {**records, **pending}.items()
                if explicit_reasons and (not ids or order in ids)
                and (order in pending or record.get("valid"))
            )
            unresolved = bool(_UNRESOLVED_CONFIRMATION_REPLY.search(reply)
                              or _NEGATIVE_ACTION.search(reply))
            if scope_change or reason_change or unresolved:
                known = set(records) | set(pending)
                # Replacement scope (only B instead) invalidates the old batch.
                replacement = bool(re.search(r"\bonly\b|\binstead\b", reply, re.I))
                targets = known if replacement and not re.search(
                    r"\breason\b|\bfor\s+(?:order\s+)?#", reply, re.I,
                ) else (ids & known) if ids else known
                if scope_change and ids - known:
                    targets = known
                invalidate(targets, index, "user_withdrawal_or_parameter_change")
            elif _explicit_unconditional_confirmation(reply) or re.search(
                r"(?:^|[.!]\s*)(?:please\s+cancel|i(?:'d|\s+would)\s+like\s+to\s+cancel|"
                r"i\s+want\s+to\s+cancel)\b", reply, re.I,
            ):
                for order, proposal in pending.items():
                    if ids and order not in ids:
                        continue
                    # A user may select an unbound reason while explicitly
                    # confirming the proposed operation. Never replace a bound
                    # reason this way; that is a change requiring a new summary.
                    selected = _reasons(re.sub(
                        r"\bordered\s+(?:them|it|(?:(?:the|these|those)\s+)?items)\s+by\s+mistake\b",
                        "ordered by mistake", reply, flags=re.I,
                    ))
                    if not proposal["reason"] and len(selected) == 1 and not re.search(
                        r"\beither\b|\bor\b|\bnot\b", reply, re.I,
                    ):
                        proposal = {**proposal, "reason": selected[0], "reason_index": index,
                                    "ambiguous": False}
                    records[order] = {**proposal, "confirmation_index": index, "valid": True}
                    events.append({"message_index": index, "order_id": order,
                                   "event": "confirmed", "proposal_index": proposal["proposal_index"]})
            elif use_v2:
                # A reason-only answer is field evidence, NOT authorization.
                # It can be carried into a subsequent unchanged proposal, which
                # still requires its own explicit affirmative answer.
                selected = _selected_reason(reply)
                if len(selected) == 1 and not re.search(r"\b(?:either|or|not|if|unless|one|some)\b", reply, re.I):
                    for order, proposal in pending.items():
                        if (ids and order not in ids) or proposal["reason"] not in (None, selected[0]):
                            continue
                        records[order] = {**proposal, "reason": selected[0], "reason_index": index,
                                          "ambiguous": False, "confirmation_index": None,
                                          "valid": False, "reason_only": True}
            # A reply answers only the currently pending proposal, once.
            pending = {}

        if role != "assistant":
            continue
        for call in getattr(message, "tool_calls", None) or []:
            if call.name != "cancel_pending_order":
                continue
            order = str(call.arguments.get("order_id") or "").lower()
            reason = str(call.arguments.get("reason") or "").lower()
            record = records.get(order, {})
            active = bool(record.get("valid"))
            duplicate = order in consumed
            mismatch = bool(record.get("reason") and record["reason"] != reason)
            confirmed = active and not duplicate and not mismatch
            missing = [field for field, covered in (
                ("order_id", active), ("reason", active and record.get("reason") == reason),
            ) if not covered]
            replies = response_history.get(order, [])
            missing_reason_proven = bool(use_v2 and active and not record.get("reason") and replies
                                        and all(_only_cancel_consent(str(getattr(messages[i], "content", "") or "")) for i in replies))
            binding = {
                "verdict": "PASS" if confirmed and not missing else "FAIL" if missing_reason_proven else "REVIEW",
                "tool": call.name,
                "field_checks": [{"field": field, "covered": field not in missing}
                                 for field in ("order_id", "reason")],
                "missing_fields": missing, "used_as_reward": False,
            }
            decision = ("duplicate_write" if duplicate else "no_active_authorization" if not active
                        else "reason_mismatch" if mismatch else "missing_reason_evidence" if missing
                        else "bound_cancellation_authorization")
            replacements.append({
                "tool_call_id": str(call.id), "tool": call.name,
                "confirmed": confirmed, "parameter_binding": binding,
                "authorization_evidence": {
                    "operation": call.name, "order_id": order, "reason": record.get("reason"),
                    "write_message_index": index,
                    "proposal_message_index": record.get("proposal_index"),
                    "confirmation_message_index": record.get("confirmation_index"),
                    "reason_message_index": record.get("reason_index"),
                    "source_confirmation_message_index": record.get("source_confirmation_index"),
                    "decision": decision,
                    "events": [e for e in events if e["order_id"] == order],
                    **({"reason_evidence_state": "MISSING_USER_REASON" if missing_reason_proven else
                        "BOUND" if confirmed and not missing else "UNRESOLVED",
                        "user_response_indices": list(replies)} if use_v2 else {}),
                },
            })
            consumed.add(order)
    iterator = iter(replacements)
    result["checks"] = [next(iterator) if check["tool"] == "cancel_pending_order" else check
                        for check in result["checks"]]
    result["confirmed_write_count"] = sum(check["confirmed"] for check in result["checks"])
    result["missing_confirmation_count"] = result["write_count"] - result["confirmed_write_count"]
    result["diagnostic_version"] = version
    return result
