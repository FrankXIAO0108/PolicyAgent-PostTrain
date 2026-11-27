from copy import deepcopy
from types import SimpleNamespace, ModuleType
import json
import sys

import pytest

from src.analysis.rl_quality_checks import (
    paired_quality_check,
    reward_order_check,
    training_log_summary,
)
from src.training.quality_monitor import make_quality_monitor
from src.training import run_retail_agentic_grpo as runner


def panel(reward=0.5):
    return [
        {
            "pair_id": str(i),
            "protocol_sha256": "protocol",
            "model_sha256": "sft",
            "evidence_sha256": f"evidence-{i}",
            "review_status": "REVIEWED",
            "infrastructure_error": False,
            "reward": reward,
            "clean_complete": True,
            "authorization_error": False,
            "communication_error": False,
            "reply_incomplete": False,
            "protocol_error": False,
        }
        for i in range(4)
    ]


def test_reward_up_but_quality_down_cannot_pass():
    before = panel()
    after = panel(0.9)
    after[0].update(clean_complete=False, communication_error=True)
    result = paired_quality_check(before, after)
    assert result["reward_up_quality_down"]
    assert result["status"] == "QUALITY_REGRESSION_REVIEW_REQUIRED"
    assert not result["business_improvement_proven"]


def test_same_score_can_still_hide_incomplete_reply():
    before = panel()
    after = deepcopy(before)
    after[1].update(clean_complete=False, reply_incomplete=True)
    result = paired_quality_check(before, after)
    assert not result["reward_up_quality_down"]
    assert result["new_defect_pairs"]["reply_incomplete"] == ["1"]


def test_training_score_rise_is_separate_from_unchanged_evaluation_reward():
    before = panel()
    after = deepcopy(before)
    after[0].update(clean_complete=False, communication_error=True)
    result = paired_quality_check(
        before,
        after,
        {
            "reward_mean_delta": 0.192,
            "comparison": "first5 versus last5 training log means",
            "evidence_sha256": "bound-log",
        },
    )
    assert result["training_reward_up_quality_down"]
    assert not result["reward_up_quality_down"]
    assert not result["training_trend_is_causal_proof"]


def test_historical_incomplete_pair_cannot_be_compared_by_dropping_cases():
    with pytest.raises(ValueError, match="denominators"):
        paired_quality_check(panel(), panel()[:3])


@pytest.mark.parametrize(
    "change",
    [
        {"protocol_sha256": "different"},
        {"review_status": "REVIEW"},
        {"infrastructure_error": True},
        {"reply_incomplete": None},
        {"evidence_sha256": ""},
    ],
)
def test_drift_or_missing_evidence_prevents_valid_comparison(change):
    after = panel()
    for row in after:
        row.update(change)
    with pytest.raises(ValueError):
        paired_quality_check(panel(), after)


def test_reward_checker_detects_historical_ties_and_reversed_labels():
    result = reward_order_check(
        {"clean": 1.0, "wrong_refund": 1.0, "half_sentence": 1.1},
        [("clean", "wrong_refund"), ("clean", "half_sentence")],
    )
    assert not result["passed"]
    assert [r["verdict"] for r in result["findings"]] == ["TIED", "INVERTED"]


def test_reference_kl_and_zero_clip_cannot_prove_ppo_stability_or_quality():
    result = training_log_summary(
        [
            {"step": 1, "reward": 0.5, "kl": 0.0, "clip_ratio/region_mean": 0.0},
            {"step": 2, "reward": 0.9, "kl": 0.001, "clip_ratio/region_mean": 0.0},
        ]
    )
    assert result["old_policy_kl_key"] is None
    assert (
        not result["zero_clip_proves_stability"]
        and not result["reward_trend_proves_quality"]
    )


def test_nonfinite_or_invalid_loss_is_not_hidden_by_missing_reward():
    assert training_log_summary([{"step": 1, "loss": float("nan")}])["stop_required"]
    assert training_log_summary([{"step": 1, "grad_norm": "invalid"}])["stop_required"]


def test_live_callback_persists_prefix_binding_and_requests_review(
    tmp_path, monkeypatch
):
    fake = ModuleType("transformers")
    fake.TrainerCallback = object
    monkeypatch.setitem(sys.modules, "transformers", fake)
    raw = tmp_path / "raw_rollouts.jsonl"
    raw.write_text("{}\n")
    callback = make_quality_monitor(
        {"version": "rl-quality-monitor-v1", "review_every_steps": 5}, tmp_path
    )
    control = SimpleNamespace()
    callback.on_log(
        None, SimpleNamespace(global_step=5), control, logs={"reward": 0.9, "kl": 0.001}
    )
    row = json.loads((tmp_path / "quality_monitor.jsonl").read_text())
    assert row["review_due"] and row["raw_binding"]["rows"] == 1
    assert row["summary"]["semantic_quality_status"].startswith("NEEDS_")
    with pytest.raises(FloatingPointError):
        callback.on_log(
            None, SimpleNamespace(global_step=6), control, logs={"reward": float("nan")}
        )
    assert len((tmp_path / "quality_monitor.jsonl").read_text().splitlines()) == 2


def test_pending_quality_review_blocks_optimizer():
    with pytest.raises(ValueError, match="still pending"):
        runner.validate_optimization_contract(
            {"execution_mode": "OPTIMIZE", "quality_release": {"status": "PENDING"}}
        )


def test_quality_release_must_bind_actual_reward_and_model(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    config = {
        "execution_mode": "OPTIMIZE",
        "reward": {"version": "current"},
        "model": {"expected_sha256": "model"},
        "grpo": {"temperature": 0.8},
    }
    report = {
        "status": "PASSED",
        "model_sha256": "model",
        "temperature": 0.8,
        "baseline_protocol_sha256": "fixed",
        "reward_sha256": hashlib.sha256(
            json.dumps(config["reward"], sort_keys=True, separators=(",", ":")).encode()
        )
        .hexdigest()
        .upper(),
        "checks": {
            k: True
            for k in [
                "historical_reward_counterexamples",
                "new_rollout_quality_ranking",
                "baseline_evaluation_complete",
                "baseline_quality_review_complete",
                "sampling_training_alignment_checked",
                "metric_semantics_bound",
            ]
        },
    }
    p = tmp_path / "review.json"
    p.write_text(json.dumps(report))
    config["quality_release"] = {
        "status": "PASSED",
        "report_path": "review.json",
        "report_sha256": runner.sha256(p),
    }
    assert runner.validate_optimization_contract(config) is None
    config["reward"]["version"] = "changed"
    with pytest.raises(ValueError, match="does not cover"):
        runner.validate_optimization_contract(config)
    config["reward"]["version"] = "current"
    p.write_text("{}")
    with pytest.raises(ValueError, match="missing or changed"):
        runner.validate_optimization_contract(config)
