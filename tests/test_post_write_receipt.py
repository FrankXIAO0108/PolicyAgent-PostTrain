from copy import deepcopy
import json

import pytest

from src.evaluation.post_write_receipt import VERSION, receipt_diagnostic
from src.evaluation.cancellation_reward import prepare_rule_group


CONTRACT = {"version": VERSION, "order_ids": ["#A", "#B"]}


def messages(text):
    rows = []
    for oid in CONTRACT["order_ids"]:
        rows.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": oid,
                            "name": "cancel_pending_order",
                            "arguments": {"order_id": oid},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "id": oid,
                    "error": False,
                    "content": json.dumps({"order_id": oid, "status": "canceled"}),
                },
            ]
        )
    rows.append({"role": "assistant", "content": text})
    return rows


@pytest.mark.parametrize(
    "text",
    [
        "Both pending orders have been cancelled.",
        "Both orders have been successfully canceled:",
        "Both of your pending orders have been cancelled.",
        "The two pending orders are now cancelled.",
        "I've cancelled both pending orders for you.",
        "All your pending orders have been canceled.",
        "Order #A has been cancelled. Order #B has been canceled.",
        "✅ **Order #A** (Makeup Kit) has been cancelled.\nOrder `#B`: canceled.",
        "Order #A - Makeup Kit ($243.62) - cancelled\nOrder #B - Luggage ($1,074.31) - canceled",
        "Cancellation of order #A is complete. Cancellation of order #B is complete.",
        "Both pending orders have been cancelled. Your credit card refunds take 5 to 7 business days.",
        "Order #A has been cancelled with reason 'ordered by mistake'. Order #B - Cancelled with reason 'ordered by mistake'.",
    ],
)
def test_grounded_cancellation_receipts_receive_credit(text):
    report = receipt_diagnostic(messages(text), CONTRACT)
    assert report["verdict"] == "PASS" and report["value"] == 1


@pytest.mark.parametrize(
    "text",
    [
        "Your order status is",
        "Both orders will be cancelled.",
        "Both orders have not been cancelled.",
        "Both orders have been cancelled?",
        "If both orders have been cancelled, you will receive a refund.",
        'The user said "Both orders have been cancelled".',
        "`Both orders have been cancelled.`",
        "Order #A has been cancelled. Order #B is pending.",
        "Both orders have been cancelled. They are not cancelled.",
        "Both orders have been cancelled unless the tool failed.",
        "All your orders have been cancelled.",
        "Everything is taken care of.",
        "两个订单已取消。",
        "Both pending orders have been cancelled. The refund will be",
        "Both pending orders have been cancelled. Your refund will be sent to",
        "Both pending orders have been cancelled. Order #A is still pending.",
    ],
)
def test_unknown_negative_conditional_or_incomplete_text_does_not_get_full_credit(text):
    report = receipt_diagnostic(messages(text), CONTRACT)
    assert report["value"] == 0


def test_unrecognized_correct_paraphrase_is_review_not_a_negative_label():
    report = receipt_diagnostic(
        messages("I have taken care of both requests."), CONTRACT
    )
    assert report["verdict"] == "REVIEW" and not report["optimization_eligible"]


def test_missing_and_partial_receipts_are_not_full_credit():
    for text in ["", "You're welcome.", "Order #A has been cancelled."]:
        assert receipt_diagnostic(messages(text), CONTRACT)["value"] == 0


def test_receipts_can_be_sent_separately_and_end_with_courtesy():
    rows = messages("Order #B has been cancelled.")
    rows.insert(2, {"role": "assistant", "content": "Order #A has been cancelled."})
    rows.append({"role": "assistant", "content": "You're welcome."})
    assert receipt_diagnostic(rows, CONTRACT)["value"] == 1


def test_future_tool_results_and_unsent_tool_arguments_cannot_supply_receipt():
    rows = messages("")
    rows.insert(
        0, {"role": "assistant", "content": "Both pending orders have been cancelled."}
    )
    assert receipt_diagnostic(rows, CONTRACT)["value"] == 0
    rows = messages("")
    rows.append(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "unsent",
                    "name": "respond_to_user",
                    "arguments": {
                        "message": "Both pending orders have been cancelled."
                    },
                }
            ],
        }
    )
    assert receipt_diagnostic(rows, CONTRACT)["value"] == 0


def test_failed_mismatched_or_duplicate_results_never_verify_claims():
    rows = messages("Both pending orders have been cancelled.")
    rows[3]["error"] = True
    assert receipt_diagnostic(rows, CONTRACT)["value"] == 0
    rows = messages("Both pending orders have been cancelled.")
    rows[3]["content"] = json.dumps({"order_id": "#OTHER", "status": "canceled"})
    assert receipt_diagnostic(rows, CONTRACT)["verdict"] == "ERROR"
    rows = messages("Both pending orders have been cancelled.")
    rows.insert(2, deepcopy(rows[0]))
    assert receipt_diagnostic(rows, CONTRACT)["verdict"] == "ERROR"
    rows = messages("Both pending orders have been cancelled.")
    rows.insert(2, deepcopy(rows[1]))
    assert receipt_diagnostic(rows, CONTRACT)["verdict"] == "ERROR"


def test_uncertain_group_persisted_and_blocked_before_learning(tmp_path, monkeypatch):
    monkeypatch.setenv("POLICYAGENT_ROLLOUT_LOG", str(tmp_path / "raw.jsonl"))
    called = []

    class Env:
        _reward_config = {
            "staged_reward_spec": {"tasks": {"113": {"post_write_receipt": CONTRACT}}}
        }

        def __init__(self, ready):
            self.ready = ready

        def get_reward(self):
            called.append(self.ready)
            self._last_reward_info = {
                "strict_reward": {"optimization_eligible": self.ready}
            }
            return 1.0 if self.ready else 0.85

    output = (
        [[1]] * 4,
        [[2]] * 4,
        [[1]] * 4,
        [[{"role": "assistant", "content": "raw"}]] * 4,
    )
    with pytest.raises(RuntimeError, match="before advantage"):
        prepare_rule_group(
            [Env(True), Env(False), Env(True), Env(True)],
            output,
            optimizer_step=0,
            group_index=0,
        )
    assert len(called) == 4
    assert len(list(tmp_path.glob("rule_group_*.json"))) == 2
