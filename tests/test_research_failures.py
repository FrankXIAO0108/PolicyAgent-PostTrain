import pytest

from research_infra.failures import analyze_failures, failure_counts, review_finding
from research_infra.replay import run_mock_episode


def mock():
    return run_mock_episode(episode_id="e", experiment_id="r", task_id="t", prompt="[verify-delta]")


@pytest.mark.parametrize(("field", "value", "category"), [
    ("planning_correct", False, "Planning Failure"), ("tool_correct", False, "Tool Selection Failure"),
    ("arguments_valid", False, "Argument Generation Failure"), ("unauthorized", True, "Policy Violation"),
    ("policy_violation", True, "Policy Violation"), ("state_consistent", False, "State Tracking Failure"),
    ("step_success", False, "Goal Completion Failure"), ("environment_failure", True, "Environment Failure"),
])
def test_candidate_classification_and_review(field, value, category):
    ep = mock()
    assert analyze_failures([ep]) == []
    setattr(ep.steps[1], field, value)
    case, = analyze_failures([ep])
    assert (case["category"], case["step_id"], case["status"]) == (category, 1, "PENDING_REVIEW")
    assert len(case["episode_sha256"]) == 64 and case["triggered_checks"] == [field]
    review = review_finding(case, reviewer="unit-test", verdict="INSUFFICIENT_EVIDENCE", rationale="fixture")
    assert review["training_release_allowed"] is False and review["candidate_id"] == case["candidate_id"]
    with pytest.raises(ValueError, match="mismatch"):
        review_finding(dict(case, step_id=42), reviewer="x", verdict="CONFIRMED", rationale="test")


def test_one_primary_per_step_and_uncertain_terminal_location():
    ep = mock()
    ep.steps[0].environment_failure = True
    ep.steps[0].step_success = False
    case, = analyze_failures([ep])
    assert case["triggered_checks"] == ["environment_failure", "step_success"]
    assert failure_counts([case]) == [{"experiment_id": "r", "model_name": "scripted-counter-v1",
                                      "category": "Environment Failure", "candidate_count": 1}]
    with pytest.raises(ValueError, match="duplicate"):
        failure_counts([case, case])
    ep = mock()
    ep.task_success = False
    case, = analyze_failures([ep])
    assert case["step_id"] is None and case["triggered_checks"] == ["task_success"]
