"""Offline matching checks; no trainer, model or provider dependencies."""
import itertools
import random

from scripts.compare_call_detail_rewards import detail_score, historical_cap, jaccard


def test_assignment_matches_independent_exhaustive_search():
    rng = random.Random(20261108)
    for _ in range(100):
        reference = [{"name": rng.choice(["read", "write"]), "arguments": {"id": rng.randrange(3)}} for _ in range(3)]
        predicted = [{"name": rng.choice(["read", "write"]), "arguments": {"id": rng.randrange(3)}} for _ in range(4)]
        best = 0
        for permutation in itertools.permutations(range(4), 3):
            value = sum(1 + (g["arguments"] == predicted[pi]["arguments"])
                        for g, pi in zip(reference, permutation) if g["name"] == predicted[pi]["name"])
            best = max(best, value)
        names = jaccard({p["name"] for p in predicted}, {g["name"] for g in reference})
        assert abs(detail_score(predicted, reference)["score"] - (names + best) / 7) < 1e-12


def test_wrong_order_receives_partial_match_but_business_cap_remains_zero():
    reference = [{"name": "cancel_pending_order", "arguments": {"order_id": "#A", "reason": "ordered by mistake"}}]
    predicted = [{"name": "cancel_pending_order", "arguments": {"order_id": "#B", "reason": "ordered by mistake"}}]
    assert detail_score(predicted, reference)["score"] == .75
    row = {"reward": {"components": {"required_write_progress": {"value": 0},
                                    "confirmation_binding": {"verdict": "FAIL"},
                                    "identity_link": {"value": 1}, "claim_evidence_consistency": {"verdict": "PASS"}},
                      "terminal_success": False, "unexpected_write_count": 1}}
    config = {"maximum": 1, "no_verified_write_cap": .25, "authorization_fail_hard_cap": 0, "unexpected_write_hard_cap": 0}
    assert historical_cap(row, config) == 0


def test_empty_reference_is_not_full_credit():
    assert detail_score([], [])["score"] is None


def test_paired_item_permutation_preserves_mapping_not_independent_lists():
    def call(old, new):
        return [{"name": "exchange", "arguments": {"item_ids": old, "new_item_ids": new}}]
    reference = call(["a", "b"], ["x", "y"])
    assert detail_score(call(["b", "a"], ["y", "x"]), reference)["score"] == 1
    assert detail_score(call(["b", "a"], ["x", "y"]), reference)["score"] < 1


def test_repeated_correct_calls_do_not_create_more_matching_slots():
    call = {"name": "read", "arguments": {"id": "a"}}
    assert detail_score([call], [call, call])["parameter_values"] == 1
    assert detail_score([call] * 10, [call])["score"] == 1
