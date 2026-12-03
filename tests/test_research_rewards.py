import pytest

from research_infra.rewards import StepRule, reward_summary, score_episode


def sample(success=True):
    return dict(episode_id="a", task_success=success, steps=[
        dict(step_id=0, tool_name="read", tool_correct=True, state_consistent=True),
        dict(step_id=1, tool_name="write", tool_correct=False, state_consistent=False)])


def test_component_weights_and_raw_alignment():
    r = score_episode(sample(), {"task_completion": 2, "tool_selection": 1, "efficiency": 1}, step_budget=1)
    assert r["episode_reward"] == .75
    assert [s["reward"] for s in r["step_rewards"]] == [1., 0.]
    assert r["components"]["tool_selection"]["inputs"]["1"] == {"tool_correct": False}
    assert score_episode(sample(), {"evidence_grounding": 1})["episode_reward"] is None


def test_reward_distribution_flags_and_plugin():
    config = {"efficiency": 1}
    a = score_episode({**sample(False), "steps": [sample(False)["steps"][0]]}, config, step_budget=1)
    b = score_episode({**sample(), "episode_id": "b"}, config, step_budget=1)
    missing = score_episode(dict(episode_id="c", task_success=None, steps=[]), config, step_budget=1)
    stats = reward_summary([a, b, missing])
    assert stats["diagnostic_flags"] == {"HIGH_REWARD_FAILED_TASK": 1}
    assert stats["population_variance"] == .0625
    assert stats["pearson_with_task_success"] == pytest.approx(-1)
    assert stats["missing"] == 1
    plugin = StepRule("state_consistent", float, "checked state", "2")
    assert score_episode(sample(), {"custom": 1}, extra_rules={"custom": plugin})["episode_reward"] == .5
    with pytest.raises(ValueError, match="Duplicate"):
        reward_summary([a, a])
    with pytest.raises(ValueError, match="recipe"):
        reward_summary([a, score_episode({**sample(), "episode_id": "b"}, {"policy_compliance": 1})])


@pytest.mark.parametrize("weights", [{}, {"unknown": 1}, {"task_completion": True},
                                     {"task_completion": -1}, {"efficiency": 1}])
def test_invalid_config(weights):
    with pytest.raises(ValueError):
        score_episode(sample(), weights)
