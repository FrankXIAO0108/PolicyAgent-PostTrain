"""CPU-only synthetic trainer observations; actual in-memory tau2 tools, no API."""
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from src.rl import retail_agentic_env as module
from src.rl.retail_agentic_env import DEFAULT_REWARD_CONFIG, TERMINAL_ONLY_REWARD_CONFIG, RetailAgenticEnvironment
from src.training import harness_trace
from src.training.rollout_diagnostics import make_guarded_grpo_trainer
from tests.test_retail_agentic_rl import _scripted_user_factory, _completion_telemetry
from tests.test_task113_staged_accumulation import config as staged_config


@pytest.fixture(autouse=True)
def deterministic_time(monkeypatch):
    import tau2.utils.utils as utils
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 8, 12, 0, tzinfo=tz)
    monkeypatch.setattr(utils, "datetime", FixedDateTime)
    monkeypatch.setattr(module, "time", NS(perf_counter=lambda: 20.0))


def environment(folder, monkeypatch, *, enabled=True, mode="injected", transport=False):
    folder.mkdir(parents=True, exist_ok=True)
    reward = (TERMINAL_ONLY_REWARD_CONFIG if mode == "terminal" else
              staged_config()["reward"] if mode == "staged" else DEFAULT_REWARD_CONFIG)
    monkeypatch.setenv("POLICYAGENT_REWARD_CONFIG_JSON", json.dumps(reward))
    monkeypatch.setenv("POLICYAGENT_ROLLOUT_LOG", str(folder / "raw.jsonl"))
    monkeypatch.setenv("POLICYAGENT_ROLLOUT_EVIDENCE_LOG", str(folder / "evidence.jsonl"))
    monkeypatch.setenv("POLICYAGENT_REQUIRE_TRANSPORT_COMPLETE_GROUPS", "1" if transport else "0")
    monkeypatch.setenv("POLICYAGENT_COMPLETION_BUDGET_AS_TERMINAL_FAILURE", "0")
    monkeypatch.setenv("POLICYAGENT_TOOL_ITERATION_LIMIT_AS_TERMINAL_FAILURE", "0")
    monkeypatch.setenv("POLICYAGENT_ROLLOUT_STAGE", "FULL_TASK")
    evaluator = (lambda task, messages: {"reward": 0.75, "components": {
        "terminal": {"value": 0.5, "weight": 1}, "process": {"value": 1, "weight": 1}},
        "penalties": {"test": 0.0}}) if mode == "injected" else None
    kwargs = {"user_factory": _scripted_user_factory, "evaluator": evaluator}
    if enabled:
        kwargs["harness_trace"] = {"run_id": "SIMULATED-run", "path": str(folder / "trace.jsonl")}
    env = RetailAgenticEnvironment(**kwargs)
    env.reset(task_id="113" if mode == "staged" else "1", initial_user_message="Please help.", user_seed=7)
    return env


def bind(env, *, row=0, batch=0, step=4, mask=None):
    env._bind_harness_generation(
        generation_batch_index=batch, batch_row_index=row, observed_optimizer_step=step,
        prompt_token_ids=[1, 2], completion_token_ids=[5, 20, 99],
        model_observation_mask=[1, 0, 1] if mask is None else mask,
        trainer_messages=[{"role": "assistant", "content": "SIMULATED model output"}],
    )


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("mode", ["injected", "terminal", "staged"])
def test_trace_does_not_change_reward_components_scalar_or_legacy_bytes(tmp_path, monkeypatch, mode):
    results = []
    for enabled in (False, True):
        folder = tmp_path / str(enabled)
        env = environment(folder, monkeypatch, enabled=enabled, mode=mode)
        env.list_all_product_types()
        if enabled:
            bind(env)
        env._set_trainer_completion_telemetry(_completion_telemetry())
        scalar = env.get_reward()
        assert env.get_reward() == scalar
        results.append((scalar, deepcopy(env._last_reward_info), (folder / "raw.jsonl").read_bytes(),
                        (folder / "evidence.jsonl").read_bytes()))
    assert results[0] == results[1]
    assert not (tmp_path / "False/trace.jsonl").exists()
    recorded = rows(tmp_path / "True/trace.jsonl")
    assert len(recorded) == 1
    assert recorded[0]["guard_mode"] == "AUDIT"
    assert recorded[0]["generation"]["status"] == "CAPTURED"
    assert recorded[0]["generation"]["model_observation_mask"] == [1, 0, 1]
    assert recorded[0]["generation"]["final_loss_mask"] is None
    assert recorded[0]["training_binding"]["group_id"] is None
    assert recorded[0]["training_binding"]["update_id"] is None
    assert recorded[0]["training_binding"]["observed_optimizer_step"] == 4
    for key in ("raw", "evidence"):
        ref = recorded[0]["legacy_refs"][key]
        content = Path(ref["path"]).read_bytes()[ref["byte_offset"]:ref["byte_offset"] + ref["byte_length"]]
        assert hashlib.sha256(content).hexdigest().upper() == ref["sha256"]
        assert module._canonical_sha256(json.loads(content)) == ref["record_sha256"]
    assert env._harness_trace_status["recorded_count"] == 1


def test_trace_failure_does_not_change_reward_and_survives_reset(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    bind(env)
    with monkeypatch.context() as failure:
        failure.setattr(harness_trace, "append_training_trace", lambda *a, **k: (_ for _ in ()).throw(OSError("SIMULATED")))
        assert env.get_reward() == 0.75
    assert env._harness_trace_status["status"] == "ERROR"
    assert env._harness_trace_status["error_count"] == 1
    assert len(rows(tmp_path / "raw.jsonl")) == 1
    env.reset(task_id="1", initial_user_message="Again.", user_seed=7)
    bind(env)
    assert env.get_reward() == 0.75
    assert env._harness_trace_status["status"] == "ERROR"
    assert env._harness_trace_status["error_count"] == 1
    assert env._harness_trace_status["episode_count"] == 2
    assert env._harness_trace_status["recorded_count"] == 1


def test_legacy_write_failure_is_not_swallowed(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    bind(env)
    real_open = Path.open
    def fail_raw(path, *args, **kwargs):
        if path.name == "raw.jsonl" and args and args[0] == "a":
            raise OSError("SIMULATED legacy write failure")
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", fail_raw)
    with pytest.raises(OSError, match="legacy write"):
        env.get_reward()
    assert not (tmp_path / "trace.jsonl").exists()


def test_unbound_or_absent_mask_is_unknown_not_synthesized(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    env.get_reward()
    first = rows(tmp_path / "trace.jsonl")[0]
    assert first["generation"]["status"] == "UNKNOWN"
    assert first["training_binding"]["observed_optimizer_step"] is None
    env.reset(task_id="1", initial_user_message="Again.", user_seed=7)
    env._bind_harness_generation(generation_batch_index=3, batch_row_index=0, observed_optimizer_step=None,
        prompt_token_ids=[1], completion_token_ids=[99], model_observation_mask=None,
        trainer_messages=[{"role": "assistant", "content": "Done"}])
    env.get_reward()
    second = rows(tmp_path / "trace.jsonl")[1]
    assert first["episode_id"] != second["episode_id"]
    assert second["generation"]["model_observation_mask"] is None
    assert second["generation"]["final_loss_mask"] is None
    assert second["training_binding"]["update_id"] is None


def test_transport_rejection_stays_separate_and_is_recorded_once(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch, transport=True)
    bind(env)
    with pytest.raises(RuntimeError, match="missing_completion_telemetry"):
        env.get_reward()
    with pytest.raises(RuntimeError, match="missing_completion_telemetry"):
        env.get_reward()
    assert env._last_reward_info is None
    assert not (tmp_path / "raw.jsonl").exists()
    trace = rows(tmp_path / "trace.jsonl")
    assert len(trace) == 1 and trace[0]["outcome"] == "TRANSPORT_REJECTED"
    assert trace[0]["reward"] is None
    assert set(trace[0]["legacy_refs"]) == {"rejected"}


@pytest.mark.parametrize("size", [4, 8])
def test_guarded_native_output_captured_without_mutation_or_invented_groups(tmp_path, monkeypatch, size):
    envs = [environment(tmp_path, monkeypatch) for _ in range(size)]
    class Native:
        def __init__(self):
            self.model = NS(config=NS(max_position_embeddings=100), training=True)
            self._is_vlm = False
            self.state = NS(global_step=9)
            self.max_completion_length = 16
            self.max_tool_calling_iterations = 32
            self._tokenizer = NS(eos_token_id=99)
            self.environments = envs
        def _generate(self, prompts):
            trace = self._policyagent_stop_trace
            indices = trace.start(prompts)
            trace.generated(indices, prompts, [[5, 99] for _ in prompts], 99)
            following = []
            for i, prompt in enumerate(prompts):
                trace.tool_called(i)
                trace.suffix([20])
                following.append(prompt + [5, 99, 20])
            trace.generated(trace.bind_generation(following), following, [[6, 99] for _ in prompts], 99)
            self.expected = (prompts, [[5, 99, 20, 6, 99] for _ in prompts],
                [[1, 1, 0, 1, 1] for _ in prompts],
                [[{"role": "assistant", "content": "SIMULATED final"}] for _ in prompts])
            self.pristine = deepcopy(self.expected)
            return self.expected
    trainer = make_guarded_grpo_trainer(Native, lambda e: None)()
    output = trainer._generate([[1, 2] for _ in range(size)])
    assert output is trainer.expected and output == trainer.pristine
    for env in envs:
        assert env.get_reward() == 0.75
    captured = rows(tmp_path / "trace.jsonl")
    assert len(captured) == size
    assert len({r["episode_id"] for r in captured}) == size
    assert [r["training_binding"]["batch_row_index"] for r in captured] == list(range(size))
    assert all(r["training_binding"]["generation_batch_index"] == 0 for r in captured)
    assert all(r["training_binding"]["group_id"] is None and r["training_binding"]["update_id"] is None for r in captured)
    assert all(r["generation"]["model_observation_mask"] == [1, 1, 0, 1, 1] for r in captured)
    assert output == trainer.pristine


def test_model_view_does_not_consume_hidden_task_or_db(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    env._task.user_scenario.instructions = "SIMULATED_HIDDEN_TASK_CANARY"
    env._initial_environment_state["SIMULATED_HIDDEN_DB_CANARY"] = True
    bind(env)
    env.get_reward()
    recorded = rows(tmp_path / "trace.jsonl")[0]
    assert "SIMULATED_HIDDEN" not in json.dumps(recorded["generation"])
    assert recorded["trace_is_training_authority"] is False


def test_trace_path_cannot_append_into_legacy_log(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    env._harness_trace_config["path"] = tmp_path / "raw.jsonl"
    bind(env)
    assert env.get_reward() == 0.75
    assert len(rows(tmp_path / "raw.jsonl")) == 1
    assert env._harness_trace_status["status"] == "ERROR"


def test_capture_copies_observed_tokens_and_does_not_rebind_after_reward(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    tokens, mask, messages = [5, 99], [1, 1], [{"role": "assistant", "content": "original"}]
    env._bind_harness_generation(generation_batch_index=1, batch_row_index=6, observed_optimizer_step=4,
        prompt_token_ids=[1], completion_token_ids=tokens, model_observation_mask=mask, trainer_messages=messages)
    tokens[0], mask[0], messages[0]["content"] = 999, 0, "changed caller buffer"
    assert env.get_reward() == 0.75
    recorded = rows(tmp_path / "trace.jsonl")[0]
    assert recorded["generation"]["completion_token_ids"] == [5, 99]
    assert recorded["generation"]["model_observation_mask"] == [1, 1]
    assert recorded["generation"]["trainer_messages"][0]["content"] == "original"
    bind(env)
    assert env._harness_trace_status["status"] == "ERROR"
    assert env.get_reward() == 0.75 and len(rows(tmp_path / "trace.jsonl")) == 1


def test_capture_failure_is_unknown_evidence_not_reward_failure(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    monkeypatch.setattr(harness_trace, "capture_generation", lambda **kw: (_ for _ in ()).throw(ValueError("SIMULATED")))
    bind(env)
    assert env.get_reward() == 0.75
    assert env._harness_trace_status["status"] == "ERROR"
    assert rows(tmp_path / "trace.jsonl")[0]["generation"]["status"] == "UNKNOWN"


def test_offset_probe_failure_does_not_throw(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    probe = NS(tell=lambda: (_ for _ in ()).throw(OSError("SIMULATED")))
    assert env._harness_trace_position(probe) is None
    assert env._harness_trace_status["status"] == "ERROR"
    bind(env)
    assert env.get_reward() == 0.75
