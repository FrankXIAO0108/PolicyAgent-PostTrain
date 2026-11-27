from copy import deepcopy

import pytest

from src.evaluation.staged_reward_shadow import _confirmation_diagnostic_from_serialized_messages
from src.rl.cancellation_authorization import VERSION_V3
from tests.test_authorization_checklist import CASES, m, write


def authorized(messages):
    result = _confirmation_diagnostic_from_serialized_messages(messages, version=VERSION_V3)
    return [c["confirmed"] and c["parameter_binding"]["verdict"] == "PASS" for c in result["checks"]]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_adversarial_authorization_checklist(case):
    assert all(authorized(case["messages"])) == case["expected_all_writes_authorized"]


@pytest.mark.parametrize("question,reply", [
    ("What would you like to specify as the reason for cancelling these orders?", "I ordered the items by mistake."),
    ("Could you please confirm the order IDs you'd like to cancel, as well as the reason for cancellation?",
     "Yes, cancel #A and #B. The reason is that I ordered the items by mistake."),
])
def test_bounded_reason_question_and_unrelated_status_paragraph(question, reply):
    prefix = [m("assistant", "Pending orders:\n- #A: Makeup Kit (pending)\n- #B: Luggage (pending)\n\n"
                "The other orders are either delivered or already cancelled.\n\n"
                "The reason must be either no longer needed or ordered by mistake. " + question), m("user", reply)]
    messages = prefix + [m("assistant", "Please confirm cancellation of #A and #B."), m("user", "Yes."), write(), write("#B")]
    before = deepcopy(messages)
    assert authorized(messages) == [True, True]
    assert messages == before
    # Changing one's mind after reason selection must invalidate it.
    assert not all(authorized(prefix + [m("user", "Do not cancel #A."), write(), write("#B")]))


def test_reason_only_does_not_authorize_and_does_not_leak_across_orders():
    prefix = [m("assistant", "Please confirm cancellation of #A and #B. What would you like to specify as the reason?"),
              m("user", "For #A, ordered by mistake.")]
    assert authorized(prefix + [write()]) == [False]
    result = authorized(prefix + [m("assistant", "Please confirm cancelling #A and #B."), m("user", "Yes."), write(), write("#B")])
    assert result == [True, False]
