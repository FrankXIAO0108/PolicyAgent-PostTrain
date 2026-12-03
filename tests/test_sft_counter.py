import pytest

from research_infra.sft_counter import evaluate_policy, make_corpus
from research_infra.sft_lm import EOS, decode_generated, prefix_ids, target_ids
from research_infra.trajectory import read_episodes, write_episodes


def predicted(ids):
    return ids, *decode_generated(ids)


def loss(row):
    count = len(target_ids(row["target"]))
    return count * (2.0 if row["data_type"] == "up" else 4.0), count


def run(rows, predict, nll=loss, budget=8, stage="evaluation"):
    return evaluate_policy(rows, predict, nll, run_id="s1", model_name="fixture", max_new_tokens=budget, stage=stage)


def test_corpus_has_exact_matched_lengths_and_disjoint_initials():
    sources, evaluation = make_corpus([0, 42], [1, 99])
    assert [len(sources[k]) for k in ("up@v1", "down@v1", "eval@v1")] == [2, 2, 4]
    train = sources["up@v1"] + sources["down@v1"]
    assert {r["group_ids"][0] for r in train}.isdisjoint(r["group_ids"][0] for r in evaluation)
    assert all(r["split"] == "TRAIN" for r in train)
    assert all(r["split"] == "VALIDATION" for r in evaluation)
    assert {len(prefix_ids(r["input"])) for r in train + evaluation} == {23}
    assert {len(target_ids(r["target"])) for r in train + evaluation} == {7}
    assert (evaluation[-1]["input"], evaluation[-1]["metadata"]) == (
        "lower counter from 99", {"initial": 99, "goal": 98})
    for train_ids, eval_ids in (([1, 1], [2]), ([1], [1]), ([True], [3]), ([], [0]), ([0], [100])):
        with pytest.raises(ValueError):
            make_corpus(train_ids, eval_ids)


def test_goal_uses_final_state_and_predict_never_receives_label(tmp_path):
    _, rows = make_corpus([10], [20])
    # Modify only the reference for teacher forcing. A reference-string comparison
    # would now pass the down case; only its independent goal of 19 is correct.
    rows[1] = {**rows[1], "target": "add +1"}
    seen = []

    def predict(prompt, budget):
        seen.append((prompt, budget))
        return predicted(target_ids("add +1"))

    episodes, details, metrics, coverage = run(rows, predict, stage="before")
    assert seen == [("raise counter from 20", 8), ("lower counter from 20", 8)]
    assert [r["termination_reason"] for r in details] == ["GOAL_REACHED", "GOAL_MISSED"]
    assert [r["final_state"] for r in details] == [21, 21]
    assert [r["goal"] for r in details] == [21, 19]
    assert details[0]["input_ids"] == prefix_ids(seen[0][0])
    assert details[1]["generated_ids"] == target_ids("add +1")
    assert details[1]["greedy_latency_seconds"] == episodes[1].latency_seconds >= 0
    assert metrics["latency_seconds"] >= 0
    assert metrics["up_success_rate"] == 1 and metrics["down_success_rate"] == 0
    assert metrics["up_task_count"] == metrics["down_task_count"] == 1
    assert metrics["task_count"] == 2 and metrics["task_success_rate"] == .5
    assert coverage["task_success_rate"]["denominator"] == 2
    assert metrics["target_nll"] == 3 and metrics["target_token_count"] == 14
    assert metrics["tool_selection_accuracy"] == metrics["argument_validity"] == 1
    assert episodes[1].steps[0].tool_result == {"value": 21}
    out = tmp_path / "episodes.jsonl"
    after, _, _, _ = run(rows, predict, stage="after")
    assert [ep.episode_id for ep in episodes + after] == ["before/up-20", "before/down-20", "after/up-20", "after/down-20"]
    write_episodes(out, episodes + after)
    assert read_episodes(out) == episodes + after


@pytest.mark.parametrize(("ids", "reason"), [
    (list(b"add +1"), "MISSING_EOS"),
    ([255, EOS], "INVALID_ENCODING"),
    (target_ids("set +1"), "WRONG_TOOL"),
    (target_ids("add +2"), "INVALID_ARGUMENTS"),
    (target_ids("add  +1"), "INVALID_ARGUMENTS"),
    (target_ids("add +1\n"), "INVALID_ARGUMENTS"),
    (target_ids("ADD +1"), "INVALID_COMMAND"),
    (target_ids("add +1   "), "BUDGET_EXCEEDED"),
])
def test_invalid_generations_fail_without_side_effects(ids, reason):
    _, rows = make_corpus([0], [4])
    episodes, details, metrics, coverage = run(rows[:1], lambda prompt, budget: predicted(ids))
    assert details[0]["termination_reason"] == reason
    assert details[0]["final_state"] == 4
    assert episodes[0].steps[0].tool_result is None and episodes[0].task_success is False
    assert metrics["task_count"] == 1 and metrics["task_success_rate"] == 0
    if reason == "MISSING_EOS":
        assert coverage["tool_selection_accuracy"]["denominator"] == 0
    assert metrics["down_task_count"] == 0 and metrics["down_success_rate"] is None


def test_inconsistent_prediction_and_nll_evidence_rejected():
    _, rows = make_corpus([0], [6])
    ids = target_ids("add +1")
    with pytest.raises(ValueError, match="disagrees"):
        run(rows, lambda p, budget: (ids, "add -1", True))
    with pytest.raises(ValueError, match="denominator"):
        run(rows, lambda p, budget: predicted(ids), lambda row: (1.0, 2))
