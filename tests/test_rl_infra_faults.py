"""CPU fault injection using real tau2 user state and the audited TRL tool loop."""
import ast
from copy import deepcopy
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.rl.retail_agentic_env import RetailAgenticEnvironment
from src.rl.user_simulator_fail_fast import UserSimulatorSystemFailure, generate_with_fail_fast
from src.training.rollout_diagnostics import (
    TRL_SOURCE_SHA256, make_guarded_grpo_trainer, make_system_failure_guard,
)


def real_user():
    from tau2.user.user_simulator import UserSimulator
    from tau2.user.user_simulator_base import UserState

    user = UserSimulator.__new__(UserSimulator)
    user.llm = "offline-test"
    user.llm_args = {}
    user.tools = []
    return user, UserState(messages=[], system_messages=[])


@pytest.mark.parametrize("failures", [0, 1, 2, 3])
def test_real_user_attempt_state_is_committed_only_on_success(failures):
    from tau2.data_model.message import AssistantMessage

    user, original = real_user()
    attempts = []

    def fake_generate(**kwargs):
        attempts.append(deepcopy(kwargs["messages"]))
        if len(attempts) <= failures:
            raise TimeoutError("injected after user state mutation")
        return AssistantMessage(role="assistant", content="Yes", cost=0.0)

    message = AssistantMessage(role="assistant", content="Confirm?")
    with patch("tau2.user.user_simulator.generate", side_effect=fake_generate):
        if failures == 3:
            with pytest.raises(UserSimulatorSystemFailure):
                generate_with_fail_fast(user.generate_next_message, message, original,
                                        task_id="1", user_seed=7, retry_delays_seconds=())
        else:
            reply, committed = generate_with_fail_fast(
                user.generate_next_message, message, original,
                task_id="1", user_seed=7, retry_delays_seconds=())
            assert reply.content == "Yes"
            assert [m.content for m in committed.messages] == ["Confirm?", "Yes"]
    assert original.messages == []
    assert all([m.content for m in prompt] == ["Confirm?"] for prompt in attempts)


def native_tool_loop():
    path = Path(__file__).resolve().parents[1] / (
        "_local_private_runs/task113_staged_acc8_20260906/"
        "behavior_snapshot_20260907_0134/grpo_trainer.py")
    if not path.exists():
        pytest.skip("Audited TRL source snapshot not present")
    assert hashlib.sha256(path.read_bytes()).hexdigest().upper() == TRL_SOURCE_SHA256
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GRPOTrainer")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_tool_call_loop")
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_tool_call_loop"]


def loop_arguments():
    return ([[{"role": "user", "content": "hello"}]], [[1]], [[2]],
            [[{"role": "assistant", "tool_calls": [{"type": "function", "function": {
                "name": "respond_to_user", "arguments": {"message": "Confirm?"}}}]}]],
            None, None, {})


@pytest.mark.parametrize("guarded", [True, False])
def test_guarded_native_tool_loop_propagates_system_failure_before_reward(guarded):
    failure = UserSimulatorSystemFailure("UPSTREAM_NETWORK_ERROR", "injected", attempts=3, abort_run=True)
    native = native_tool_loop()
    phases = []

    def broken(**kwargs):
        raise failure

    class Base:
        _tool_call_loop = native

        def _get_tool_suffix_ids(self, messages):
            phases.append("continued_after_failure")
            return []

    trainer = (make_guarded_grpo_trainer(Base, lambda event: None) if guarded
               else make_system_failure_guard(Base))()
    original = [{"respond_to_user": broken}]
    trainer._sync_tool_dicts = original
    trainer._async_tool_dicts = [{}]
    trainer.max_tool_calling_iterations = 1
    trainer.use_vllm = False
    trainer.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100))
    trainer._is_vlm = False
    trainer.max_completion_length = 20
    with pytest.raises(UserSimulatorSystemFailure) as caught:
        trainer._tool_call_loop(*loop_arguments())
        phases.extend(["reward", "loss", "backward", "optimizer"])
    assert caught.value is failure
    assert phases == []
    assert trainer._sync_tool_dicts is original


def test_environment_rejects_reward_after_swallowed_user_system_failure():
    failure = UserSimulatorSystemFailure("UPSTREAM_NETWORK_ERROR", "injected", attempts=3, abort_run=True)
    calls = []
    user = SimpleNamespace(generate_next_message=lambda *_: (_ for _ in ()).throw(failure))
    with patch.dict(os.environ, {"POLICYAGENT_REQUIRE_TRANSPORT_COMPLETE_GROUPS": "0"}):
        env = RetailAgenticEnvironment(user_factory=lambda *_: (user, []),
                                       evaluator=lambda *_: calls.append("reward") or {"reward": 1.0})
    env.reset(task_id="1", initial_user_message="Help")
    with patch("src.rl.retail_agentic_env.generate_with_fail_fast", side_effect=failure):
        with pytest.raises(UserSimulatorSystemFailure):
            env.respond_to_user("Hello")
    with pytest.raises(UserSimulatorSystemFailure):
        env.get_reward()
    assert calls == []
    assert env._customer_turns == 0
    assert len(env._messages) == 2
    with pytest.raises(UserSimulatorSystemFailure):
        env.list_all_product_types()
    env.reset(task_id="1", initial_user_message="Help")
    assert env.get_reward() == 1.0


def test_empty_response_does_not_commit_mutated_state():
    state = {"messages": []}

    def request(message, attempt_state):
        attempt_state["messages"].append(message)
        return SimpleNamespace(content=""), attempt_state

    with pytest.raises(UserSimulatorSystemFailure):
        generate_with_fail_fast(request, "Hello", state, task_id="1", user_seed=0)
    assert state == {"messages": []}


def test_logging_failure_cannot_downgrade_user_system_error():
    with patch("src.rl.user_simulator_fail_fast._append_failure", side_effect=OSError("disk full")):
        with pytest.raises(UserSimulatorSystemFailure) as caught:
            generate_with_fail_fast(lambda *_: (_ for _ in ()).throw(TimeoutError("injected")),
                                    "Hello", [], task_id="1", user_seed=0, retry_delays_seconds=())
    assert caught.value.category == "UPSTREAM_NETWORK_ERROR"
    assert "logging unavailable" in caught.value.__notes__[0]
