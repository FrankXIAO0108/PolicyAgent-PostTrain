"""Wall-clock accounting and observation parity; no model or network use."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.rl.profiling import (
    current_profiler, make_profiled_trainer, profile_session, profiled_run, span,
)
from src.rl.retail_agentic_env import RetailAgenticEnvironment
from src.rl.user_simulator_fail_fast import UserSimulatorSystemFailure, generate_with_fail_fast


def test_nested_wall_time_is_not_double_counted(tmp_path):
    ticks = iter([0., 1., 3., 5.])
    with profile_session(tmp_path, clock=lambda: next(ticks)):
        with span("outer"):
            with span("inner"):
                pass
    summary = json.loads((tmp_path / "profile_summary.json").read_text())
    assert summary["stages"]["outer"]["total_wall_seconds"] == 5
    assert summary["stages"]["outer"]["total_self_wall_seconds"] == 3
    assert summary["stages"]["inner"]["total_wall_seconds"] == 2
    rows = [json.loads(x) for x in (tmp_path / "profile_events.jsonl").read_text().splitlines()]
    assert rows[0]["parent_span_id"] == rows[1]["span_id"]
    assert current_profiler() is None


def test_profile_io_failure_preserves_original_exception(tmp_path):
    failure = RuntimeError("business error")
    with profile_session(tmp_path) as profiler:
        with patch.object(Path, "open", side_effect=OSError("disk full")):
            with pytest.raises(RuntimeError) as caught:
                with span("failure"):
                    raise failure
        assert caught.value is failure
        assert profiler.write_errors == 1
    summary = json.loads((tmp_path / "profile_summary.json").read_text())
    assert summary["status"] == "DEGRADED"
    assert summary["stages"]["failure"]["errors"] == 1


def test_disabled_profile_is_noop_and_enabled_rejects_old_output(tmp_path):
    @profiled_run
    def run(preflight, output_dir, **kwargs):
        with span("something"):
            return "result"

    assert run({}, tmp_path) == "result"
    assert list(tmp_path.iterdir()) == []
    assert run({}, tmp_path, profile_enabled=True) == "result"
    with pytest.raises(FileExistsError):
        run({}, tmp_path, profile_enabled=True)


def episode():
    from tau2.data_model.message import UserMessage

    def reply(message, state):
        state.append(message.content)
        return UserMessage(role="user", content="Yes"), state

    with patch.dict(os.environ, {"POLICYAGENT_REQUIRE_TRANSPORT_COMPLETE_GROUPS": "0"}):
        env = RetailAgenticEnvironment(
            user_factory=lambda *_: (SimpleNamespace(generate_next_message=reply), []),
            evaluator=lambda *_: {"reward": .25})
    env.reset(task_id="1", initial_user_message="Hello", user_seed=7)
    tools = env.list_all_product_types()
    reply_text = env.respond_to_user("Confirm?")
    reward = env.get_reward()
    # Timestamps and elapsed clocks are observations, not behavioral equality.
    return {"tools": tools, "reply": reply_text, "reward": reward,
            "messages": [(m.role, m.content) for m in env._messages],
            "state": deepcopy(env._environment.tools.db.model_dump()),
            "user_state": env._user_state}


def test_profile_enabled_preserves_real_environment_outputs(tmp_path):
    baseline = episode()
    with profile_session(tmp_path):
        measured = episode()
    assert measured == baseline
    summary = json.loads((tmp_path / "profile_summary.json").read_text())
    assert {"environment_reset", "environment_construct", "task_load", "user_turn",
            "user_state_copy", "user_attempt", "tool_execute", "reward_episode"} <= set(summary["stages"])
    rows = [json.loads(x) for x in (tmp_path / "profile_events.jsonl").read_text().splitlines()]
    assert all(r["episode_id"] == 1 for r in rows)
    assert "Confirm?" not in (tmp_path / "profile_events.jsonl").read_text()


def test_attempts_and_backoff_are_separate_and_failed_state_is_not_committed(tmp_path):
    attempts = []

    def request(message, state):
        state.append(message)
        attempts.append(list(state))
        raise TimeoutError("injected")

    with profile_session(tmp_path):
        with pytest.raises(UserSimulatorSystemFailure):
            generate_with_fail_fast(request, "payload", [], task_id="1", user_seed=0,
                                    sleep_fn=lambda _: None)
    stages = json.loads((tmp_path / "profile_summary.json").read_text())["stages"]
    assert stages["user_attempt"]["count"] == stages["user_attempt"]["errors"] == 3
    assert stages["user_retry_backoff"]["count"] == 2
    assert attempts == [["payload"]] * 3


def test_trainer_wrapper_preserves_return_values_and_records_binding(tmp_path):
    class Base:
        state = SimpleNamespace(global_step=3)

        def _generate_and_score_completions(self, inputs):
            return self._generate(inputs)

        def _generate(self, inputs):
            return {"token_ids": inputs, "mask": [1, 0, 1], "advantage": .5}

    inputs = [1, 2, 3]
    with profile_session(tmp_path):
        result = make_profiled_trainer(Base)()._generate_and_score_completions(inputs)
    assert result == Base()._generate_and_score_completions(inputs)
    rows = [json.loads(x) for x in (tmp_path / "profile_events.jsonl").read_text().splitlines()]
    assert all(r["generation_batch_index"] == 0 and r["optimizer_step"] == 3 for r in rows)


def test_sampling_control_flow_is_not_counted_as_failure(tmp_path):
    from src.training.rollout_diagnostics import _Generated

    with profile_session(tmp_path):
        with pytest.raises(_Generated):
            with span("generation_and_scoring"):
                raise _Generated(())
    summary = json.loads((tmp_path / "profile_summary.json").read_text())
    assert summary["stages"]["generation_and_scoring"]["errors"] == 0
