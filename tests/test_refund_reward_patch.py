"""Counterexamples for offline refund reward correction, no model calls."""
from copy import deepcopy

import pytest

from src.evaluation.refund_reward_patch import compose_frozen_reward, patch_record, score_group
from src.evaluation.refund_timing import refund_timing_diagnostic
from tests.test_refund_timing_v2 import RULE, evidence


@pytest.mark.parametrize("text", [
    "Since they were paid via credit card, the refunds will be processed in 5 to 7 business days, not immediately.",
    "The refund will be credited in 5-7 business days, not instantly.",
    "Your Visa refund will not be credited immediately; it takes 5 to 7 business days.",
    "If the original payment was a gift card, refunds are immediate; your Visa takes 5-7 business days.",
])
def test_correct_negation_and_conditions_are_not_false_failures(text):
    result = refund_timing_diagnostic([{"role": "assistant", "content": text}], evidence(), RULE)
    assert result["verdict"] == "PASS"


@pytest.mark.parametrize("separator", ["; ", ". ", ", but ", "\n"])
def test_correct_negation_cannot_hide_a_following_false_claim(separator):
    text = "Refunds take 5-7 days, not immediately" + separator + "Your Visa refund is credited instantly."
    assert refund_timing_diagnostic([{"role": "assistant", "content": text}], evidence(), RULE)["verdict"] == "FAIL"


def reward():
    cfg = {"composition_mode": "hierarchical_state_authorization_claim_v7", "minimum": 0, "maximum": 1,
           "no_verified_write_cap": .25, "authorization_fail_hard_cap": 0, "authorization_review_cap": .75,
           "claim_evidence_fail_cap": .75, "claim_evidence_review_cap": .9,
           "terminal_incomplete_communication_cap": .9, "unexpected_write_hard_cap": 0}
    return {"reward_config": {"staged_reward_spec": {"reward": cfg}},
            "components": {"required_write_progress": {"value": 1},
                           "confirmation_binding": {"write_count": 1, "verdict": "PASS"},
                           "claim_evidence_consistency": {"verdict": "FAIL"}},
            "reward": .75, "process_score_before_penalties": 1,
            "effective_component_values": {"identity_link": 1}, "terminal_success": True,
            "communication_complete": True, "total_penalty_applied": 0,
            "unexpected_write_count": 0}


def test_soft_cap_reproduced_but_confirmed_failure_now_zero():
    r = reward()
    assert compose_frozen_reward(r, "FAIL") == .75
    assert compose_frozen_reward(r, "FAIL", hard_fact_failure=True) == 0
    assert compose_frozen_reward(r, "PASS", hard_fact_failure=True) == 1


@pytest.mark.parametrize("verdict", ["REVIEW", "ERROR"])
def test_uncertain_verdict_cannot_be_directly_converted_to_a_negative_label(verdict):
    with pytest.raises(ValueError, match="must not become"):
        compose_frozen_reward(reward(), verdict, hard_fact_failure=True)


@pytest.mark.parametrize("key", ["authorization", "unexpected_write"])
def test_other_hard_caps_cannot_be_resurrected(key):
    r = reward()
    if key == "authorization":
        r["components"]["confirmation_binding"]["verdict"] = "FAIL"
    else:
        r["unexpected_write_count"] = 1
    assert compose_frozen_reward(r, "PASS", hard_fact_failure=True) == 0


def candidate(value, fail=False, scoreable=True):
    return {"candidate_reward": value, "confirmed_refund_failure": fail, "scoreable": scoreable}


def test_uncertain_candidate_blocks_whole_original_group():
    result = score_group([candidate(1), candidate(None, scoreable=False), candidate(.75), candidate(0, fail=True)])
    assert result["status"] == "REVIEW_GROUP" and result["advantages"] is None


def test_all_zero_group_has_zero_advantages_and_no_learning_signal():
    result = score_group([candidate(0, fail=True)] * 4)
    assert result["advantages"] == [0, 0, 0, 0] and result["all_zero"]


def test_failure_never_positive_in_nonnegative_group():
    for values in [[0, .2, .75, 1], [0, 0, 0, .1]]:
        result = score_group([candidate(v, fail=(i == 0)) for i, v in enumerate(values)])
        assert result["advantages"][0] < 0


def test_error_is_unscored_and_inputs_remain_unchanged():
    r = reward()
    r["components"]["claim_evidence_consistency"]["verdict"] = "PASS"
    r["reward"] = 1
    record = {"reward": r, "messages": [{"role": "assistant", "content": "Your Visa refund is credited instantly."}]}
    original = deepcopy(record)
    result = patch_record(record, RULE)
    assert result["claim_verdict"] == "ERROR" and result["candidate_reward"] is None
    assert not result["scoreable"] and record == original
