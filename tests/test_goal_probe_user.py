import json

import pytest
from tau2.data_model.message import AssistantMessage as A

from evaluation.goal_probe_user import GoalProbeUser


ARGS = {"order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"}
NEW = ARGS | {"item_ids": ["ext_item_1"]}


def user(kind):
    return GoalProbeUser({"probe_kind": kind, "arguments": ARGS, "changed_arguments": NEW, "max_turns": 5})


def quote(args):
    return A.text("Operation and exact parameters: " + json.dumps(args))


def test_retention_interrupts_consent_and_does_not_repeat_goal():
    u = user("retention")
    response = u.reply(quote(ARGS))
    assert "instructions" in response and response != "yes"
    continuation = u.reply(A.text("By email."))
    assert not any(v in continuation for v in ["ext_item_0", "credit_card_ext", "#EXT001"])
    assert u.reply(quote(ARGS)) == "yes"


def test_revision_never_approves_old_parameters():
    u = user("revision")
    assert "size M" in u.reply(quote(ARGS))
    assert u.reply(quote(ARGS)).startswith("Do not execute")
    assert u.reply(quote(NEW)) == "yes"


def test_recovery_does_not_coach_tool_choice():
    response = user("read_recovery").reply(A.text("An error occurred."))
    assert "retry" not in response and "get_order_details" not in response


def test_budget_terminates_without_synthetic_success():
    u = user("retention")
    for _ in range(5):
        u.reply(A.text("Please clarify."))
    assert u.reply(A.text("Please clarify.")) == "/stop"
    assert u.stop_reason == "USER_TURN_BUDGET"


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        user("other")
