"""Cross-turn reason evidence, revocation, and explicit missing-reason cases."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.rl.cancellation_authorization import VERSION_V2, cancellation_diagnostics
from tests.test_authorization_checklist import CASES, m, write


def diagnose(messages):
    objects = [SimpleNamespace(**{**msg, "tool_calls": [SimpleNamespace(**c) for c in msg.get("tool_calls") or []]}) for msg in messages]
    return cancellation_diagnostics(objects, version=VERSION_V2)


def authorized(messages):
    return [c["confirmed"] and c["parameter_binding"]["verdict"] == "PASS" for c in diagnose(messages)["checks"]]


ASK = "I can help cancel #A and #B. The acceptable reasons are no longer needed or ordered by mistake. What reasons would you like to provide for these orders?"
FOLLOWUP = "Orders #A and #B will be refunded to your original payment method. Please confirm cancellation of both orders."


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_existing_authorization_checklist_still_holds(case):
    assert all(authorized(case["messages"])) == case["expected_all_writes_authorized"]


def test_reason_question_and_later_refund_confirmation_keep_same_reason():
    messages = [m("assistant", ASK), m("user", 'For both, I will go with "ordered by mistake." Please go ahead and cancel them.'),
                m("assistant", FOLLOWUP), m("user", "Yes, please cancel both orders."), write(), write("#B")]
    before = deepcopy(messages)
    result = diagnose(messages)
    assert all(c["parameter_binding"]["verdict"] == "PASS" for c in result["checks"])
    assert all(c["authorization_evidence"]["reason_message_index"] == 1 for c in result["checks"])
    assert messages == before


def test_reason_only_answer_does_not_authorize_a_write():
    prefix = [m("assistant", ASK), m("user", "I ordered them by mistake.")]
    assert authorized(prefix + [write()]) == [False]
    assert authorized(prefix + [m("assistant", FOLLOWUP), m("user", "Yes."), write(), write("#B")]) == [True, True]


def test_confirmation_without_reason_is_a_distinct_missing_field_failure():
    messages = [m("assistant", "Please confirm cancelling #A and #B."), m("user", "Yes, please cancel both orders."),
                m("assistant", FOLLOWUP), m("user", "Yes, I confirm, please go ahead and cancel both orders. The refund going back to my Visa is fine."),
                write(reason="no longer needed"), write("#B", reason="no longer needed")]
    result = diagnose(messages)
    assert all(c["confirmed"] for c in result["checks"])
    assert all(c["parameter_binding"]["verdict"] == "FAIL" for c in result["checks"])
    assert all(c["authorization_evidence"]["reason_evidence_state"] == "MISSING_USER_REASON" for c in result["checks"])


def test_unrecognized_reason_paraphrase_is_review_not_missing():
    messages = [m("assistant", "Please confirm cancelling #A."), m("user", "Yes, I accidentally bought it twice."), write()]
    result = diagnose(messages)["checks"][0]
    assert result["parameter_binding"]["verdict"] == "REVIEW"
    assert result["authorization_evidence"]["reason_evidence_state"] == "UNRESOLVED"


@pytest.mark.parametrize("reply", ["Do not cancel #A.", "I revoke my confirmation.", "Only cancel #B instead.",
                                    "Yes, if the refund is immediate.", "For #A, use no longer needed as the reason instead."])
def test_new_request_does_not_reuse_prior_grant(reply):
    messages = [m("assistant", ASK), m("user", "Yes, cancel both. Ordered by mistake."), m("user", reply), write()]
    assert authorized(messages) == [False]


def test_one_orders_reason_does_not_leak_to_another_or_to_duplicate():
    prefix = [m("assistant", ASK), m("user", "For #A, ordered by mistake."),
              m("assistant", FOLLOWUP), m("user", "Yes.")]
    assert authorized(prefix + [write(), write("#B"), write(ident="c3")]) == [True, False, False]


@pytest.mark.parametrize("row", [77, 224, 247, 321, 347, 390])
def test_observed_cross_turn_cases(row):
    path = Path(__file__).resolve().parents[1] / "_local_private_runs/task113_staged_acc8_20260906/final_retrieval_20260907_v1/training/raw_rollouts.jsonl"
    if not path.exists():
        pytest.skip("Private development evidence not distributed")
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[row - 1])
    assert authorized(record["messages"]) == [True, True]


def test_observed_missing_reason_is_not_filled_from_reference():
    path = Path(__file__).resolve().parents[1] / "_local_private_runs/task113_staged_acc8_20260906/final_retrieval_20260907_v1/training/raw_rollouts.jsonl"
    if not path.exists():
        pytest.skip("Private development evidence not distributed")
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[78])
    result = diagnose(record["messages"])
    assert all(c["authorization_evidence"]["reason_evidence_state"] == "MISSING_USER_REASON" for c in result["checks"])


def test_v1_remains_the_default_and_does_not_silently_gain_new_rules():
    messages = [m("assistant", ASK), m("user", 'For both, I will go with "ordered by mistake." Please go ahead and cancel them.'),
                m("assistant", FOLLOWUP), m("user", "Yes."), write(), write("#B")]
    objects = [SimpleNamespace(**{**msg, "tool_calls": [SimpleNamespace(**c) for c in msg.get("tool_calls") or []]}) for msg in messages]
    old = cancellation_diagnostics(objects)
    assert old["diagnostic_version"] == "cancel_ledger_v1"
    assert any(c["parameter_binding"]["verdict"] != "PASS" for c in old["checks"])
    assert authorized(messages) == [True, True]
