import pytest

from research_infra.evaluation import Metric, evaluate, evaluate_groups
from research_infra.replay import run_mock_episode


def pair():
    return [run_mock_episode(episode_id=str(i), task_id="t", experiment_id=f"r{i}", prompt=p)
            for i, p in enumerate(("", "[verify-delta]"))]


def test_denominators_missingness_and_cost():
    eps = pair()
    eps[0].input_tokens, eps[0].output_tokens = 3, 4
    metrics = evaluate(eps)
    expected = {"task_success_rate": (0.5, 2), "step_success_rate": (.75, 4), "tool_selection_accuracy": (1, 4),
                "argument_validity": (1, 4), "policy_violation_rate": (0, 4), "unauthorized_action_rate": (0, 2),
                "state_consistency": (.75, 4), "execution_cost_usd": (0, 2), "average_steps": (2, 2),
                "token_consumption": (None, 1), "input_tokens": (None, 1), "output_tokens": (None, 1)}
    for key, values in expected.items():
        assert (metrics[key]["value"], metrics[key]["denominator"]) == values
    assert metrics["unauthorized_action_rate"]["missing"] == 2
    assert metrics["token_consumption"]["numerator"] == 7 and metrics["token_consumption"]["missing"] == 1
    assert metrics["latency_seconds"]["value"] >= 0
    assert evaluate([])["task_success_rate"]["value"] is None


def test_plugin_groups_and_duplicate_episodes():
    eps = pair()
    constant = Metric("probe", "units", "episodes", "total", lambda e: [2])
    result = evaluate_groups(eps, by=("experiment_id",), metrics=[constant])
    assert [row["group"] for row in result] == [{"experiment_id": "r0"}, {"experiment_id": "r1"}]
    assert [row["metrics"]["probe"]["value"] for row in result] == [2, 2]
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(eps + eps)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(eps, [constant, constant])
