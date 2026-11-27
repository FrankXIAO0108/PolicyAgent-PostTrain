"""Trace opt-in validation is CPU-only and precedes paid/GPU setup."""
from pathlib import Path

import pytest

from src.training.run_retail_agentic_grpo import prepare_harness_trace


def test_disabled_trace_preserves_old_config_and_makes_no_files(tmp_path):
    config = {}
    assert prepare_harness_trace(config, tmp_path, sample_only=False, guarded_generation=False) is None
    assert config == {} and not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", [1, "true", {}, None])
def test_trace_requires_explicit_boolean(tmp_path, value):
    with pytest.raises(ValueError, match="boolean"):
        prepare_harness_trace({"harness_trace": value}, tmp_path, sample_only=False, guarded_generation=True)


@pytest.mark.parametrize("sample,guarded", [(True, True), (False, False), (True, False)])
def test_unsupported_trace_modes_rejected_without_files_or_network(tmp_path, sample, guarded):
    with pytest.raises(ValueError, match="guarded training only"):
        prepare_harness_trace({"harness_trace": True}, tmp_path, sample_only=sample, guarded_generation=guarded)
    assert not list(tmp_path.iterdir())


def test_enabled_trace_is_run_scoped_not_group_or_update_evidence(tmp_path):
    first = prepare_harness_trace({"harness_trace": True}, tmp_path, sample_only=False, guarded_generation=True)
    second = prepare_harness_trace({"harness_trace": True}, tmp_path, sample_only=False, guarded_generation=True)
    assert first["run_id"] != second["run_id"]
    assert set(first) == {"run_id", "path"}
    assert Path(first["path"]) == (tmp_path / "harness_trace.jsonl").resolve()
    assert not list(tmp_path.iterdir())


def test_runner_rejects_sampling_trace_before_any_gpu_or_api_initialization(tmp_path, monkeypatch):
    from src.training import rollout_diagnostics, run_retail_agentic_grpo as runner
    monkeypatch.setattr(rollout_diagnostics, "validate_generation_safety", lambda config: True)
    def forbidden(*args, **kwargs):
        pytest.fail("Trace configuration validation must precede GPU/API setup")
    monkeypatch.setattr(runner, "check_runtime", forbidden)
    monkeypatch.setattr(runner, "probe_user_simulator_api", forbidden)
    with pytest.raises(ValueError, match="guarded training only"):
        runner.run({"config": {"harness_trace": True}}, tmp_path / "invalid", sample_only=True)


def test_cli_flag_is_explicit_and_old_dispatch_remains_compatible(tmp_path, monkeypatch):
    from agent import cli
    calls = []
    monkeypatch.setattr(cli, "chat", lambda *args, **kwargs: calls.append((args, kwargs)))
    arguments = ["chat", "--model-config", str(tmp_path / "config.json"), "--output-dir", str(tmp_path / "out")]
    assert cli.main(arguments) == 0
    assert calls[-1][1] == {}
    assert cli.main(arguments + ["--shadow-turns"]) == 0
    assert calls[-1][1] == {"shadow_turns": True}


def test_whole_run_trace_summary_detects_lost_and_duplicate_environment_records(tmp_path):
    import json
    from src.training.harness_trace import append_training_trace, capture_generation
    from src.training.run_retail_agentic_grpo import summarize_harness_trace
    raw = tmp_path / "raw.jsonl"
    record = {"reward": {"reward": 0.0}, "task_id": "SIMULATED"}
    payload = (json.dumps(record) + "\n").encode()
    raw.write_bytes(payload)
    trace = {"run_id": "SIMULATED", "path": tmp_path / "trace.jsonl"}
    generated = capture_generation(generation_batch_index=0, batch_row_index=0, observed_optimizer_step=0,
        prompt_token_ids=[1], completion_token_ids=[2], model_observation_mask=[1], trainer_messages=[])
    append_training_trace(trace, episode_id="SIMULATED-episode", task_id="SIMULATED", user_seed=0,
        generation=generated, legacy_records={"raw": (raw, 0, len(payload), record)}, outcome="REWARD_RECORDED", reward=0.0)
    assert summarize_harness_trace(trace, expected_raw_rows=1, expected_rejected_rows=0)["status"] == "COUNTS_AND_REFS_VERIFIED"
    lost = summarize_harness_trace(trace, expected_raw_rows=2, expected_rejected_rows=0)
    assert lost["status"] == "INCOMPLETE" and "TRACE_NATIVE_RECORD_COUNT_MISMATCH" in lost["problems"]
    content = trace["path"].read_bytes()
    trace["path"].write_bytes(content + content)
    assert summarize_harness_trace(trace, expected_raw_rows=2, expected_rejected_rows=0)["status"] == "INCOMPLETE"
    trace["path"].write_bytes(content)
    raw.write_bytes(b"tampered")
    assert summarize_harness_trace(trace, expected_raw_rows=1, expected_rejected_rows=0)["status"] == "INCOMPLETE"


def test_trace_summary_missing_file_is_diagnostic_not_new_training_failure(tmp_path):
    from src.training.run_retail_agentic_grpo import summarize_harness_trace
    result = summarize_harness_trace({"run_id": "SIMULATED", "path": tmp_path / "missing"}, expected_raw_rows=4, expected_rejected_rows=0)
    assert result["status"] == "INCOMPLETE"
    assert result["exact_group_update_mapping"] == "UNKNOWN"
