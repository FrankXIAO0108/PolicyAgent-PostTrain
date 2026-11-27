from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.analysis.temperature_group import analyze_group, fingerprint
from src.training.rollout_diagnostics import (
    bind_sampling_runtime,
    validate_sampling_request,
)
from src.training.run_retail_agentic_grpo import validate_optimization_contract


def config(t=0.8):
    return {
        "execution_mode": "ROLLOUT_DIAGNOSTIC",
        "claims": {"rl_train_task_only": True},
        "grpo": {
            "learning_rate": 0.0,
            "beta": 0.0,
            "use_vllm": False,
            "num_generations": 4,
            "temperature": t,
            "top_p": 1.0,
            "top_k": 0,
            "max_completion_length": 12288,
        },
        "data": {"task_ids": ["113"], "max_tasks": 1, "train_subset": "rl_train"},
        "rollout": {"stage": "FULL_TASK"},
        "diagnostic": {
            "strict_opening_manifest_binding": True,
            "expected_tasks": 1,
            "expected_rollouts": 4,
            "expected_rollouts_per_task": 4,
            "groups_per_task": 1,
            "group_size": 4,
        },
        "sampling": {
            "mode": "STOCHASTIC_GROUP_SAMPLING",
            "contract_version": "temperature-comparison-n4-v1",
            "do_sample": True,
            "temperature": t,
            "top_p": 1.0,
            "top_k": 0,
        },
    }


@pytest.mark.parametrize("temperature", [0.6, 0.8, 1.0])
def test_frozen_temperature_arms(temperature):
    result = validate_sampling_request(config(temperature), 12288, 1)
    assert (
        result["temperature"] == temperature and result["actual_num_generations"] == 4
    )


@pytest.mark.parametrize(
    "path,value",
    [
        ("temperature", 0.7),
        ("top_p", 0.9),
        ("top_k", 10),
        ("top_k", False),
        ("do_sample", False),
    ],
)
def test_other_sampling_changes_fail_closed(path, value):
    c = config()
    c["sampling"][path] = value
    with pytest.raises(ValueError):
        validate_sampling_request(c, 12288, 1)


@pytest.mark.parametrize("temperature", [0.6, 0.8, 1.0])
def test_each_temperature_is_bound_to_the_actual_decoder(temperature):
    contract = validate_sampling_request(config(temperature), 12288, 1)
    options = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
    trainer = SimpleNamespace(
        args=SimpleNamespace(num_generations=4),
        num_generations=4,
        generation_config=SimpleNamespace(**options),
        generation_kwargs=options.copy(),
    )
    assert (
        bind_sampling_runtime(trainer, contract)["effective_temperature"] == temperature
    )
    trainer.generation_kwargs["temperature"] = 0.7
    with pytest.raises(RuntimeError, match="temperature"):
        bind_sampling_runtime(trainer, contract)


def test_legacy_temperature_contract_is_not_silently_relaxed():
    c = config(0.6)
    c["sampling"]["contract_version"] = "fixed-n4-single-group-v1"
    with pytest.raises(ValueError):
        validate_sampling_request(c, 12288, 1)


def test_unselected_training_cannot_start():
    with pytest.raises(ValueError, match="disabled"):
        validate_optimization_contract(
            {
                "execution_mode": "OPTIMIZE",
                "claims": {"parameter_update_allowed": False},
            }
        )
    with pytest.raises(ValueError, match="pending"):
        validate_optimization_contract(
            {
                "execution_mode": "OPTIMIZE",
                "temperature_selection": {"status": "PENDING"},
            }
        )


def sample(rewards=(0.0, 1.0, 0.0, 1.0)):
    rows = []
    completions = []
    diagnostics = []
    for i, r in enumerate(rewards):
        rows.append(
            {
                "task_id": "113",
                "user_seed": 1,
                "reward": {
                    "reward": r,
                    "user_stopped": True,
                    "terminal_success": True,
                    "tool_error_count": 0,
                },
            }
        )
        completions.append(
            [
                {
                    "role": "assistant",
                    "content": f"phrasing {i}",
                    "tool_calls": [
                        {
                            "id": f"uuid-{i}",
                            "name": "get_order_details",
                            "arguments": {"order_id": "#A"},
                        }
                    ],
                }
            ]
        )
        diagnostics.append(
            {
                "raw_row_index": i,
                "candidate_index": i,
                "stop_flags": [],
                "trajectory_transport_complete": True,
                "stop_reason": "USER_STOP_AND_MODEL_EOS",
            }
        )
    group = {
        "status": "COMPLETED",
        "completions": completions,
        "diagnostics": diagnostics,
        "rewards_observational_only": list(rewards),
    }
    return rows, group


def reviews(rows, g, qualities):
    return [
        {
            "candidate_index": i,
            "quality": q,
            "reason": "Test-reviewed evidence",
            "evidence_sha256": fingerprint(
                {"raw": rows[i], "completion": g["completions"][i]}
            ),
        }
        for i, q in enumerate(qualities)
    ]


def test_wording_variation_is_not_business_path_diversity_or_a_quality_label():
    r, g = sample((1.0, 1.0, 1.0, 1.0))
    result = analyze_group(r, g)
    assert result["actor_unique_count"] == 4
    assert result["nonempty_business_paths"] == result["nonempty_argument_paths"] == 1
    assert result["zero_advantage_group"]
    assert (
        result["clean_complete_count"] is None
        and not result["useful_discriminative_group"]
    )


def test_generated_call_ids_do_not_create_fake_diversity():
    r, g = sample()
    for completion in g["completions"]:
        completion[0]["content"] = "same"
    assert analyze_group(r, g)["actor_unique_count"] == 1


def test_arguments_and_tool_choice_have_separate_views():
    r, g = sample()
    g["completions"][1][0]["tool_calls"][0]["arguments"]["order_id"] = "#B"
    result = analyze_group(r, g)
    assert (
        result["nonempty_business_paths"] == 1
        and result["nonempty_argument_paths"] == 2
    )


def test_inverted_reward_is_not_useful_even_when_variance_is_high():
    r, g = sample((1.0, 0.0, 1.0, 0.0))
    result = analyze_group(
        r,
        g,
        reviews(
            r, g, ["VALID_FAILURE", "CLEAN_COMPLETE", "VALID_FAILURE", "CLEAN_COMPLETE"]
        ),
    )
    assert result["quality_reward_counts"]["inverted"] == 4
    assert not result["useful_discriminative_group"]


def test_clean_vs_bad_ties_are_detected():
    r, g = sample((1.0, 1.0, 1.0, 1.0))
    result = analyze_group(
        r,
        g,
        reviews(
            r, g, ["VALID_FAILURE", "CLEAN_COMPLETE", "VALID_FAILURE", "CLEAN_COMPLETE"]
        ),
    )
    assert result["quality_reward_counts"]["tied"] == 4


def test_correct_quality_separation_is_useful_but_does_not_select_temperature():
    r, g = sample()
    result = analyze_group(
        r,
        g,
        reviews(
            r, g, ["VALID_FAILURE", "CLEAN_COMPLETE", "VALID_FAILURE", "CLEAN_COMPLETE"]
        ),
    )
    assert result["useful_discriminative_group"] and result["clean_complete_count"] == 2
    assert result["temperature_selection"] == "NOT_PERFORMED"


def test_zero_unfinished_penalty_does_not_mean_completion():
    r, g = sample()
    r[0]["reward"].update(user_stopped=False, unfinished_interaction_penalty=0.0)
    g["diagnostics"][0]["stop_reason"] = "MODEL_EOS_BEFORE_USER_STOP"
    assert analyze_group(r, g)["normal_end_count"] == 3


def test_missing_or_duplicate_bindings_and_stale_reviews_are_rejected():
    r, g = sample()
    bad = deepcopy(g)
    bad["diagnostics"][1]["raw_row_index"] = 0
    with pytest.raises(ValueError):
        analyze_group(r, bad)
    rev = reviews(r, g, ["CLEAN_COMPLETE"] * 4)
    r[0]["reward"]["tool_error_count"] = 1
    with pytest.raises(ValueError, match="hash"):
        analyze_group(r, g, rev)


def test_protocol_failure_is_separate_from_normal_termination():
    r, g = sample()
    g["diagnostics"][0]["stop_flags"] = ["PARSE_OR_PROTOCOL_ERROR"]
    result = analyze_group(r, g)
    assert result["normal_end_count"] == 3 and result["valid_candidate_count"] == 3
