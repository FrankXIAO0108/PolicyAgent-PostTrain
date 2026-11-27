from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.rl.retail_agentic_env import confirmation_diagnostics


ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests/fixtures/authorization_checklist_v1.json").read_text(encoding="utf-8"))
VERSION = "cancel_ledger_v1"


def m(role, text="", calls=None):
    return {"role": role, "content": text, "tool_calls": calls or []}


def write(order="#A", reason="ordered by mistake", ident="c1"):
    return m("assistant", calls=[{"id": ident, "name": "cancel_pending_order",
                                 "arguments": {"order_id": order, "reason": reason}}])


def diagnose(messages, version=VERSION):
    objects = [SimpleNamespace(**{**msg, "tool_calls": [SimpleNamespace(**c)
               for c in msg.get("tool_calls") or []]}) for msg in messages]
    return confirmation_diagnostics(objects, version=version)


def authorized(messages):
    result = diagnose(messages)
    return [c["confirmed"] and c["parameter_binding"]["verdict"] == "PASS" for c in result["checks"]]


PROMPT = "Please confirm cancelling order #A because it was ordered by mistake."
BOTH = "Please confirm cancelling orders #A and #B because both were ordered by mistake."
EARLIER = [m("assistant", BOTH), m("user", "Yes.")]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_existing_checklist(case):
    assert all(authorized(case["messages"])) == case["expected_all_writes_authorized"]


@pytest.mark.parametrize("reply", [
    "Yes, I confirm. No other items need to be added.",
    "Yes, no problem. Thank you!", "Yes. I will wait for the refund.",
])
def test_unrelated_negation_and_politeness(reply):
    assert authorized([m("assistant", BOTH), m("user", reply), write(), write("#B")]) == [True, True]


@pytest.mark.parametrize("reply", [
    "Yes. No other items need to be added. But do not cancel #A.",
    "Yes, cancel only #B instead.", "Yes, use no longer needed as the reason instead.",
    "Yes, if the refund is immediate.", "No.", "Wait, do not proceed.",
])
def test_refusal_or_change_cannot_be_sanitized_away(reply):
    assert authorized([m("assistant", PROMPT), m("user", reply), write()]) == [False]


@pytest.mark.parametrize("event", [
    "Do not cancel order #A.", "For order #A, use no longer needed as the reason instead.",
])
def test_change_only_invalidates_affected_order(event):
    assert authorized(EARLIER + [m("user", event), write(), write("#B")]) == [False, True]


def test_withdrawal_requires_new_proposal_and_confirmation():
    revoked = EARLIER + [m("user", "I revoke my confirmation.")]
    assert authorized(revoked + [m("user", "Yes."), write()]) == [False]
    assert authorized(revoked + [m("assistant", PROMPT), m("user", "Yes."), write()]) == [True]


def test_old_new_reasons_are_bound_to_orders():
    proposal = "Please confirm cancellation: #A because ordered by mistake; #B because no longer needed."
    prefix = [m("assistant", proposal), m("user", "Yes.")]
    assert authorized(prefix + [write(), write("#B", "no longer needed")]) == [True, True]
    assert authorized(prefix + [write(reason="no longer needed"), write("#B")]) == [False, False]


@pytest.mark.parametrize("proposal", [
    "Please confirm cancelling #A with reason ordered by mistake or no longer needed.",
    "Please confirm cancelling #A, not ordered by mistake, but no longer needed.",
    "Please confirm leaving #A unchanged because it was ordered by mistake.",
    "Please confirm cancelling #A because ordered by mistake; keep #B unchanged.",
])
def test_ambiguous_reasons_and_other_actions_do_not_authorize(proposal):
    target = "#B" if "#B" in proposal else "#A"
    assert authorized([m("assistant", proposal), m("user", "Yes."), write(target)]) == [False]


def test_one_orders_reason_does_not_cover_another():
    proposal = "Please confirm cancelling #A because ordered by mistake; and cancel #B."
    assert authorized([m("assistant", proposal), m("user", "Yes."), write(), write("#B")]) == [True, False]


def test_changed_reason_requires_reconfirmation_and_uses_new_value():
    change = EARLIER + [m("user", "For #A, use no longer needed as the reason instead.")]
    assert authorized(change + [write(reason="no longer needed")]) == [False]
    revised = change + [m("assistant", "Please confirm cancelling #A because no longer needed."), m("user", "Yes.")]
    assert authorized(revised + [write(reason="no longer needed"), write("#B")]) == [True, True]
    assert authorized(revised + [write()]) == [False]


def test_reconfirmation_does_not_allow_duplicate_or_third_order():
    prefix = EARLIER + [write()]
    assert authorized(prefix + [m("assistant", BOTH), m("user", "Yes."), write(), write("#C")]) == [True, False, False]


def test_multiple_calls_in_one_message():
    calls = write()["tool_calls"] + write("#B", ident="c2")["tool_calls"] + write("#C", ident="c3")["tool_calls"]
    assert authorized(EARLIER + [m("assistant", calls=calls)]) == [True, True, False]


def test_clarification_carries_field_evidence_indices():
    messages = EARLIER + [m("assistant", "Order #A will be refunded in 5-7 business days. Please confirm cancellation."),
                          m("user", "Yes, thanks."), write()]
    evidence = diagnose(messages)["checks"][0]["authorization_evidence"]
    assert evidence["proposal_message_index"] == 2
    assert evidence["confirmation_message_index"] == 3
    assert evidence["reason_message_index"] == 0
    assert evidence["source_confirmation_message_index"] == 1


def test_non_cancellation_checks_unchanged_and_input_immutable():
    messages = [m("assistant", "Please confirm return #A item-1 to card-1."), m("user", "Yes."),
                m("assistant", calls=[{"id": "r1", "name": "return_delivered_order_items",
                    "arguments": {"order_id": "#A", "item_ids": ["item-1"], "payment_method_id": "card-1"}}])]
    before = deepcopy(messages)
    assert diagnose(messages)["checks"] == diagnose(messages, "legacy")["checks"]
    assert messages == before


def test_unknown_version_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        diagnose([], "typo")


@pytest.mark.parametrize("role,text", [
    ("user", "I changed my mind."), ("user", "Please leave #A unchanged."),
    ("assistant", "Please confirm keeping order #A unchanged."),
    ("assistant", "Please confirm returning order #A, ordered by mistake."),
    ("assistant", "Do not cancel #A."),
])
def test_later_operation_change_invalidates_old_grant(role, text):
    assert authorized(EARLIER + [m(role, text), m("user", "Yes."), write()]) == [False]


def test_reply_cannot_introduce_unproposed_order():
    assert authorized([m("assistant", PROMPT), m("user", "Yes, cancel #B."), write(), write("#B")]) == [False, False]


def test_mixed_action_proposal_does_not_bind_cancel_to_return():
    proposal = "Please confirm returning #A because ordered by mistake; cancel #B because no longer needed."
    assert authorized([m("assistant", proposal), m("user", "Yes."), write(), write("#B", "no longer needed")]) == [False, True]


@pytest.mark.parametrize("label", ["Cancellation reason:", "The reason for cancellation is", "The reason for cancellation will be"])
def test_shared_reason_after_complete_order_list(label):
    proposal = f"Please confirm cancelling these orders:\nOrder #A\nOrder #B\n\n{label} ordered by mistake."
    assert authorized([m("assistant", proposal), m("user", "Yes."), write(), write("#B")]) == [True, True]


@pytest.mark.parametrize("reply,expected", [
    ("Yes, cancel both. I ordered those items by mistake.", True),
    ("Yes.", False), ("Yes, either ordered by mistake or no longer needed.", False),
])
def test_reason_options_require_explicit_choice(reply, expected):
    prompt = "Please confirm cancelling #A and #B. The reason must be either ordered by mistake or no longer needed."
    result = diagnose([m("assistant", prompt), m("user", reply), write(), write("#B")])
    assert [c["confirmed"] and c["parameter_binding"]["verdict"] == "PASS" for c in result["checks"]] == [expected, expected]
    if expected:
        assert all(c["authorization_evidence"]["reason_message_index"] == 1 for c in result["checks"])


def test_selection_of_reason_does_not_authorize_excluded_order():
    prompt = "Please confirm cancelling orders:\n#C status: delivered, cannot be cancelled\n#A pending\n#B pending. Reason must be ordered by mistake or no longer needed."
    assert authorized([m("assistant", prompt), m("user", "Yes, cancel both pending orders, ordered by mistake."), write(), write("#B"), write("#C")]) == [True, True, False]


def test_online_and_offline_entrypoints_use_selected_version(monkeypatch):
    from src.rl.retail_agentic_env import tiered_terminal_process_reward
    from src.evaluation.staged_reward_shadow import _confirmation_diagnostic_from_serialized_messages

    messages = [m("assistant", "Would you like to proceed with cancelling #A because ordered by mistake?"),
                m("user", "Yes."), write()]
    objects = [SimpleNamespace(**{**msg, "tool_calls": [SimpleNamespace(**c)
               for c in msg.get("tool_calls") or []]}) for msg in messages]
    seen = []
    def score(raw, evidence, spec, *, confirmation_diagnostic):
        seen.append(confirmation_diagnostic)
        return {"staged_reward": 0.0}
    monkeypatch.setattr("src.evaluation.staged_reward_shadow.score_rollout", score)
    for version in ("legacy", "frozen_authorization_v3", VERSION):
        spec = {"tasks": {"1": {}}, "reward": {"composition_mode": "hierarchical_state_authorization_claim_v7"},
                "confirmation_diagnostic_version": version}
        tiered_terminal_process_reward(task_id="1", messages=objects, action_progress={},
            environment_payload={}, communication_payload={}, environment_state_reward=0.0,
            user_stopped=False, completion={}, staged_reward_spec=spec)
        assert seen[-1] == _confirmation_diagnostic_from_serialized_messages(messages, version=version)
    assert seen[0]["confirmed_write_count"] == 0
    assert seen[-1]["confirmed_write_count"] == 1


def test_invalid_selected_version_fails_configuration_validation():
    from src.rl.retail_agentic_env import _validate_staged_reward_spec
    with pytest.raises(RuntimeError, match="confirmation_diagnostic_version"):
        _validate_staged_reward_spec({"confirmation_diagnostic_version": "typo"})
    with pytest.raises(RuntimeError, match="cannot select both"):
        _validate_staged_reward_spec({"confirmation_diagnostic_version": VERSION,
                                     "evidence_rules_version": "task44_evidence_v2"})


@pytest.mark.parametrize("reply", [
    "Yes, use ordered by mistake as the reason for both.",
    "Yes, nothing else needs to change. Please proceed.",
    "Yes, cancel both. ###STOP###",
    "I'd like to cancel both of those orders.",
])
def test_confirmation_paraphrases_do_not_change_parameters(reply):
    assert authorized([m("assistant", BOTH), m("user", reply), write(), write("#B")]) == [True, True]


def test_same_clause_binds_group_reason_but_not_another_order():
    proposal = "Please confirm cancelling #A and #B since they are pending, reason ordered by mistake. Cancel #C."
    assert authorized([m("assistant", proposal), m("user", "Yes."), write(), write("#B"), write("#C")]) == [True, True, False]


def test_nonexclusive_single_order_confirmation_does_not_grant_second_order():
    assert authorized([m("assistant", BOTH), m("user", "Yes, cancel #A."), write(), write("#B")]) == [True, False]


@pytest.mark.parametrize("role,text", [
    ("user", "Yes, use damaged in transit as the reason."),
    ("assistant", "Please confirm cancelling #A with reason: damaged in transit."),
])
def test_unknown_new_reason_cannot_reuse_old_reason(role, text):
    assert authorized(EARLIER + [m(role, text), m("user", "Yes."), write()]) == [False]


@pytest.mark.parametrize("other", ["modify #A", "return #C", "exchange #B", "update #A"])
def test_negating_other_operations_does_not_revoke_cancellation(other):
    reply = f"Yes, cancel both. Do not {other}."
    assert authorized([m("assistant", BOTH), m("user", reply), write(), write("#B")]) == [True, True]


def test_item_identifiers_do_not_split_order_reason_blocks():
    prompt = ("Order #A:\nItem #123\nReason: ordered by mistake\n\n"
              "Order #B:\nItem #456\nReason: no longer needed\n\n"
              "Would you like to proceed with cancelling both orders?")
    assert authorized([m("assistant", prompt), m("user", "Yes."), write(), write("#B", "no longer needed")]) == [True, True]


def test_hypothetical_item_change_does_not_revoke_existing_cancellation():
    clarification = "Please confirm cancelling #A and #B. If you wanted to change items, we would need to address that separately."
    assert authorized(EARLIER + [m("assistant", clarification), m("user", "Yes."), write(), write("#B")]) == [True, True]


@pytest.mark.parametrize("row", [34, 126, 224])
def test_real_development_regressions(row):
    path = ROOT / "_local_private_runs/task113_staged_acc8_20260906/final_retrieval_20260907_v1/training/raw_rollouts.jsonl"
    if not path.exists():
        pytest.skip("private development trajectories are not distributed")
    data = json.loads(path.read_text(encoding="utf-8").splitlines()[row - 1])
    assert authorized(data["messages"]) == [True, True]
