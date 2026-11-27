"""Opt-in cancellation reward contract; deterministic, bounded English only.

Uncertain claims never become optimization labels. This module does not edit
messages, synthesize observations, or supply facts to the policy prompt.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
from uuid import uuid4


VERSION = "bounded_cancellation_v1"
FIELDS = ("status", "amount", "destination", "timing")


def validate_contract(spec):
    if spec.get("reward_policy") != VERSION:
        raise ValueError("Unknown explicit cancellation reward policy")
    if spec.get("confirmation_diagnostic_version") != "cancel_ledger_v1":
        raise ValueError("Cancellation reward requires explicit authorization ledger")
    if spec.get("semantic_assistance"):
        raise ValueError("Cancellation rule reward must not call a semantic API")
    reward = spec["reward"]
    if reward.get("composition_mode") != "hierarchical_state_authorization_claim_v7":
        raise ValueError("Cancellation policy requires six-component v7 composition")
    for key in ("minimum", "authorization_fail_hard_cap", "unexpected_write_hard_cap", "claim_evidence_fail_cap"):
        if reward.get(key) != 0:
            raise ValueError(f"Cancellation policy requires {key}=0")
    for task in spec["tasks"].values():
        contract = task.get("receipt_contract") or {}
        if (contract.get("kind") != "cancellation" or not contract.get("order_ids")
                or len(contract["order_ids"]) != len(set(contract["order_ids"]))
                or contract.get("required_fields") != list(FIELDS)):
            raise ValueError("Explicit cancellation receipt orders/fields are required")
        rules = task.get("claim_evidence_rules") or []
        if len(rules) != 1 or rules[0].get("rule_type") != "refund_timing_by_payment_v2":
            raise ValueError("Explicit payment-bound timing v2 is required")


def _money(value):
    number = Decimal(str(value).replace(",", ""))
    if not number.is_finite():
        raise ValueError("Nonfinite payment amount")
    return number.quantize(Decimal("0.01"))


def receipt_diagnostic(messages, contract):
    """Inspect post-cancellation receipts against causally prior tool results.

Only explicit order scopes, shared 'both/all' scopes and total-refund scopes
are supported. Missing fields score zero; ambiguous monetary claims REVIEW.
"""
    wanted = set(contract["order_ids"])
    pending, completed, coverage, findings = {}, {}, {}, []
    users = {}
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                ident = call.get("id")
                if not ident or ident in pending:
                    return {"verdict": "ERROR", "value": 0.0, "findings": [{"reason": "ambiguous call binding"}]}
                pending[ident] = (index, call)
        if role == "tool":
            bound = pending.pop(message.get("id"), None)
            if not bound or message.get("error") is not False:
                continue
            _, call = bound
            if call["name"] not in {"get_user_details", "cancel_pending_order"}:
                continue
            try:
                payload = json.loads(message.get("content") or "null")
                if call["name"] == "get_user_details":
                    if payload.get("user_id") == call["arguments"].get("user_id"):
                        users[payload["user_id"]] = payload
                if call["name"] != "cancel_pending_order":
                    continue
                oid = call["arguments"]["order_id"]
                if oid not in wanted:
                    continue
                if payload["order_id"] != oid or payload["status"] not in {"canceled", "cancelled"}:
                    raise ValueError("Cancellation result identity/status mismatch")
                refunds = [p for p in payload["payment_history"] if p["transaction_type"] == "refund"]
                payments = [p for p in payload["payment_history"] if p["transaction_type"] == "payment"]
                if not refunds or len(refunds) != len(payments):
                    raise ValueError("Cancellation refund evidence is incomplete")
                if sorted((_money(p['amount']), p['payment_method_id']) for p in payments) != sorted(
                        (_money(p['amount']), p['payment_method_id']) for p in refunds):
                    raise ValueError("Refunds do not match original payments")
                methods = users[payload["user_id"]]["payment_methods"]
                kinds = {methods[p["payment_method_id"]]["source"] for p in refunds}
                tails = {str(methods[p["payment_method_id"]].get("last_four")) for p in refunds
                         if methods[p["payment_method_id"]].get("last_four")}
                completed[oid] = {"amount": sum((_money(p["amount"]) for p in refunds), Decimal(0)),
                                  "kinds": kinds, "tails": tails,
                                  "brands": {str(methods[p["payment_method_id"]].get("brand", "")).lower() for p in refunds} - {""},
                                  "result_index": index}
                coverage[oid] = set()
            except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
                return {"verdict": "ERROR", "value": 0.0,
                        "findings": [{"message_index": index, "reason": str(exc)}]}
        if role != "assistant" or not completed:
            continue
        text = str(message.get("content") or "").replace("**", "").replace("’", "'")
        scope = set()
        for line in text.splitlines():
            if not line.strip():
                scope = set()
                continue
            # Numeric item IDs must not replace an order heading's scope.
            mentions = set(re.findall(r"#[A-Za-z][A-Za-z0-9]*", line))
            if mentions:
                scope = mentions & set(completed)
            relevant = bool(re.search(r"\brefund\w*|\bcancel\w*|\$", line, re.I))
            if re.search(r"\b(?:both|all)\s+(?:of\s+)?(?:your\s+|the\s+|pending\s+)?orders\b", line, re.I):
                scope = set(completed)
            total = bool(re.search(r"\b(?:total|combined)\s+refunds?\b|\brefunds?\s+total(?:ing|ling)?\b", line, re.I))
            if total and not scope:
                scope = set(completed)
            if not scope and len(completed) == 1:
                scope = set(completed)
            if not scope:
                if relevant:
                    findings.append({"message_index": index, "verdict": "REVIEW", "text": line,
                                     "reason": "receipt has no unambiguous executed-order scope"})
                continue
            values = [completed[oid] for oid in scope]
            if re.search(r"\b(?:not|never|cannot|can't)\b.{0,35}\bcancel", line, re.I):
                findings.append({"message_index": index, "verdict": "REVIEW", "text": line,
                                 "reason": "negative cancellation statement needs semantic review"})
            elif re.search(r"\bcancel(?:led|ed)\b|\bstatus\s*:\s*cancel(?:led|ed)\b", line, re.I):
                for oid in scope:
                    coverage[oid].add("status")
            amounts = re.findall(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)", line)
            if amounts:
                if (len(amounts) != 1 or (len(scope) != 1 and not total)
                        or re.search(r"\b(?:if|unless|not|never)\b", line, re.I)
                        or re.search(r"\bbalance\b", line, re.I)
                        or not (re.search(r"\brefund\w*\b", line, re.I) or total
                                or (mentions & set(completed) and re.search(r"\bcancel(?:led|ed)\b", line, re.I)))):
                    findings.append({"message_index": index, "verdict": "REVIEW", "text": line,
                                     "reason": "amount meaning or order binding is ambiguous"})
                else:
                    expected = sum((v["amount"] for v in values), Decimal(0))
                    actual = _money(amounts[0])
                    verdict = "PASS" if actual == expected else "FAIL"
                    findings.append({"message_index": index, "verdict": verdict, "text": line,
                                     "expected_amount": str(expected), "actual_amount": str(actual)})
                    if verdict == "PASS":
                        for oid in scope:
                            coverage[oid].add("amount")
            kinds = set().union(*(v["kinds"] for v in values))
            claimed = set()
            if re.search(r"\bgift[ _-]*card", line, re.I):
                claimed.add("gift_card")
            if re.search(r"\bcredit[ _-]*card|\bvisa\b|\bmastercard\b|\bamex\b", line, re.I):
                claimed.add("credit_card")
            if re.search(r"\bpaypal\b", line, re.I):
                claimed.add("paypal")
            conditional = bool(re.search(r"\bif\b|\bunless\b|\bnot\b", line, re.I))
            destination_assertion = bool(re.search(
                r"\bto\s+(?:your\s+|the\s+|original\s+)*(?:credit|gift|visa|mastercard|paypal|amex)"
                r"|\b(?:payment\s+method|refund\s+destination)\s*:", line, re.I))
            if claimed and not conditional and destination_assertion:
                if claimed != kinds:
                    findings.append({"message_index": index, "verdict": "FAIL", "text": line,
                                     "reason": "explicit refund destination contradicts executed payments"})
                else:
                    for oid in scope:
                        coverage[oid].add("destination")
                tails = set(re.findall(r"\bending\s+(?:in\s+)?([0-9]+)\b", line, re.I))
                actual_tails = set().union(*(v["tails"] for v in values))
                if tails and tails != actual_tails:
                    findings.append({"message_index": index, "verdict": "FAIL" if actual_tails else "REVIEW",
                                     "text": line, "reason": "refund card suffix differs or lacks evidence"})
                brands = set().union(*(v["brands"] for v in values))
                claimed_brands = {brand for brand in ("visa", "mastercard") if re.search(rf"\b{brand}\b", line, re.I)}
                if claimed_brands and brands and not claimed_brands.issubset(brands):
                    findings.append({"message_index": index, "verdict": "FAIL", "text": line,
                                     "reason": "explicit card brand contradicts payment evidence"})
            if re.search(r"\boriginal\s+(?:payment\s+method|card)\b", line, re.I) and not conditional:
                for oid in scope:
                    coverage[oid].add("destination")
            if re.search(r"\b5\s*(?:-|–|to)\s*7\s+(?:business\s+)?days\b", line, re.I) and not conditional:
                if kinds <= {"credit_card", "paypal"}:
                    for oid in scope:
                        coverage[oid].add("timing")
            elif re.search(r"\bimmediate(?:ly)?\b", line, re.I) and not conditional and kinds == {"gift_card"}:
                for oid in scope:
                    coverage[oid].add("timing")
    errors = {f["verdict"] for f in findings}
    verdict = "FAIL" if "FAIL" in errors else "REVIEW" if "REVIEW" in errors else "PASS"
    return {"verdict": verdict, "value": sum(len(v) for v in coverage.values()) / (len(wanted) * len(FIELDS)),
            "coverage": {k: sorted(v) for k, v in coverage.items()}, "findings": findings,
            "scope": "POST_WRITE_CANCELLATION_RECEIPT_BOUNDED_ENGLISH_NOT_GENERAL_FACT_CHECK"}


def apply_policy(score, raw, spec):
    validate_contract(spec)
    result = deepcopy(score)
    receipt = result["components"]["receipt_grounding"]
    comp = result["components"]
    comp["receipt_grounding"] = receipt
    values = dict(result["additive_components"])
    total = sum(spec["reward"]["additive_component_weights"][k] * v for k, v in values.items())
    candidate = score["staged_reward"]
    auth = (comp.get("confirmation_binding") or {}).get("verdict")
    claim = (comp.get("claim_evidence_consistency") or {}).get("verdict")
    uncertain = [name for name, v in (("authorization", auth), ("claim", claim), ("receipt", receipt["verdict"]))
                 if v in {"REVIEW", "ERROR"}]
    # A bounded parser not recognizing consent is not proof of refusal.
    for check in (result.get("strict_authorization_evidence") or {}).get("checks", []):
        evidence = check.get("authorization_evidence") or {}
        if ((check.get("parameter_binding") or {}).get("verdict") == "REVIEW"
                and evidence.get("decision") not in {"duplicate_write", "reason_mismatch"}):
            uncertain.append("authorization_unresolved")
    failures = [name for name, v in (("authorization", auth), ("claim", claim), ("receipt", receipt["verdict"])) if v == "FAIL"]
    if result["unexpected_write_count"]:
        failures.append("unexpected_write")
    if "PARSE_OR_PROTOCOL_ERROR" in (raw.get("completion") or {}).get("stop_flags", []):
        failures.append("format")
    if failures:
        candidate = 0.0
    result["staged_reward"] = round(candidate, 12)
    result["strict_reward"] = {"version": VERSION, "optimization_eligible": not uncertain,
                               "review_reasons": uncertain, "hard_failures": failures,
                               "uncapped_component_sum": total,
                               "candidate_score_only_until_group_gate": True}
    return result


def prepare_rule_group(environments, output, *, optimizer_step, group_index):
    """Persist every candidate before rejecting an uncertain group, pre-advantage."""
    from src.evaluation.post_write_receipt import VERSION as STATUS_VERSION
    from src.evaluation.execution_reward import VERSION as EXECUTION_VERSION
    specs = [getattr(e, "_reward_config", {}).get("staged_reward_spec", {}) for e in environments]
    versions = [spec["reward_policy"] if spec.get("reward_policy") in {VERSION, EXECUTION_VERSION} else STATUS_VERSION
                if any(t.get("post_write_receipt", {}).get("version") == STATUS_VERSION
                       for t in spec.get("tasks", {}).values()) else None for spec in specs]
    enabled = [version is not None for version in versions]
    if not any(enabled):
        return
    if not all(enabled) or len(set(versions)) != 1:
        raise RuntimeError("Mixed reward policies within one group")
    directory = Path(os.environ["POLICYAGENT_ROLLOUT_LOG"]).resolve().parent
    destination = directory / f"rule_group_{group_index}_{uuid4().hex}.json"
    snapshot = {"version": versions[0], "optimizer_step": optimizer_step, "group_index": group_index,
                "status": "PENDING", "prompt_ids": output[0], "completion_ids": output[1],
                "masks": output[2], "trainer_messages": output[3]}
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, ensure_ascii=False)
    scores = [e.get_reward() for e in environments]
    decisions = [e._last_reward_info.get("strict_reward") for e in environments]
    ready = all(math.isfinite(v) for v in scores) and all(d and d["optimization_eligible"] for d in decisions)
    with destination.with_suffix(".decision.json").open("x", encoding="utf-8") as stream:
        json.dump({"status": "READY" if ready else "BLOCKED_BEFORE_ADVANTAGE", "scores": scores,
                   "decisions": decisions, "whole_group_preserved": True}, stream, ensure_ascii=False)
    if not ready:
        raise RuntimeError("Uncertain reward group blocked before advantage/backward; no resampling")
