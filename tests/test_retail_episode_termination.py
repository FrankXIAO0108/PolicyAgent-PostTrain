"""Offline regression tests for an absorbing Retail episode stop boundary."""
from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.rl.retail_agentic_env import RetailAgenticEnvironment


class ScriptedUser:
    def __init__(self, stop_marker):
        self.stop_marker = stop_marker
        self.calls = 0

    def generate_next_message(self, message, state):
        from tau2.data_model.message import UserMessage

        self.calls += 1
        state.append(message.content)
        # A second call would reopen the conversation in the buggy environment.
        content = self.stop_marker if self.calls == 1 else "Please continue."
        return UserMessage(role="user", content=content), state


@pytest.fixture
def make_environment(monkeypatch):
    for name in (
        "POLICYAGENT_ROLLOUT_LOG", "POLICYAGENT_ROLLOUT_EVIDENCE_LOG",
        "POLICYAGENT_REWARD_CONFIG_JSON", "POLICYAGENT_REQUIRE_TRANSPORT_COMPLETE_GROUPS",
        "POLICYAGENT_TOOL_ITERATION_LIMIT_AS_TERMINAL_FAILURE",
        "POLICYAGENT_COMPLETION_BUDGET_AS_TERMINAL_FAILURE", "POLICYAGENT_ROLLOUT_STAGE",
    ):
        monkeypatch.delenv(name, raising=False)

    def make(stop_marker="###STOP###"):
        env = RetailAgenticEnvironment(
            tasks_loader=lambda split: [SimpleNamespace(id="stop-regression", initial_state=None)],
            user_factory=lambda *args: (ScriptedUser(stop_marker), []),
            evaluator=lambda task, messages: {"reward": 1.0, "message_count": len(messages)},
        )
        env.reset(task_id="stop-regression", initial_user_message="Please help with my order.")
        return env

    return make


def snapshot(env):
    return deepcopy({
        "db": env._environment.tools.db.model_dump(mode="json"),
        "messages": env._messages,
        "dialogue": env._user_dialogue,
        "user_state": env._user_state,
        "tool_counter": env._tool_counter,
        "customer_turns": env._customer_turns,
        "user_calls": env._user.calls,
        "user_stopped": env._user_stopped,
        "runtime_stop_signals": env._runtime_stop_signals,
    })


@pytest.mark.parametrize("marker", ["###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###"])
@pytest.mark.parametrize("operation", ["query", "write", "user"])
def test_no_business_or_user_activity_after_terminal_user_message(make_environment, marker, operation):
    env = make_environment(marker)
    assert env.respond_to_user("Goodbye.") == marker
    assert env._user_stopped
    before = snapshot(env)
    order = next(o for o in env._environment.tools.db.orders.values() if o.status == "pending")

    with pytest.raises(RuntimeError, match="EPISODE_ALREADY_TERMINATED") as rejected:
        if operation == "query":
            env.list_all_product_types()
        elif operation == "write":
            env.cancel_pending_order(order.order_id, "no longer needed")
        else:
            env.respond_to_user("Can I do anything else?")

    assert rejected.value.category == "MODEL_PROTOCOL"
    assert rejected.value.retryable is False
    assert snapshot(env) == before
    assert env._episode_protocol_violations[-1]["code"] == "EPISODE_ALREADY_TERMINATED"
    assert env._episode_protocol_violations[-1]["operation"] == {
        "query": "list_all_product_types", "write": "cancel_pending_order",
        "user": "respond_to_user",
    }[operation]


def test_reset_opens_new_episode_and_drops_previous_protocol_diagnostics(make_environment):
    env = make_environment()
    env.respond_to_user("Goodbye.")
    with pytest.raises(RuntimeError, match="EPISODE_ALREADY_TERMINATED"):
        env.list_all_product_types()
    env.reset(task_id="stop-regression", initial_user_message="A new independent request.")
    assert not env._user_stopped
    assert env._episode_protocol_violations == []
    assert json.loads(env.list_all_product_types())
    assert env._tool_counter == 1
    assert env._user.calls == 0


def test_post_stop_rejection_preserves_reward_and_bound_export(make_environment, monkeypatch, tmp_path):
    env = make_environment()
    raw_path, evidence_path = tmp_path / "raw.jsonl", tmp_path / "evidence.jsonl"
    monkeypatch.setenv("POLICYAGENT_ROLLOUT_LOG", str(raw_path))
    monkeypatch.setenv("POLICYAGENT_ROLLOUT_EVIDENCE_LOG", str(evidence_path))
    env.respond_to_user("Goodbye.")
    with pytest.raises(RuntimeError, match="EPISODE_ALREADY_TERMINATED"):
        env.respond_to_user("Reopen the conversation.")
    assert env.get_reward() == 1.0
    assert env.get_reward() == 1.0
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert len(rows) == 1
    assert rows[0]["tool_calls"] == 0
    assert rows[0]["customer_turns"] == 1
    assert rows[0]["evidence_sha256"] == evidence["evidence_sha256"]
    assert rows[0]["episode_protocol_violations"] == evidence["episode_protocol_violations"]
    assert rows[0]["episode_protocol_violations"][0]["category"] == "MODEL_PROTOCOL"
    assert evidence["state_diff"] == []


def test_normal_user_stop_allows_non_tool_eos_telemetry_and_reward(make_environment):
    env = make_environment()
    env.respond_to_user("Goodbye.")
    # Native GRPO still generates its ordinary non-tool ending after user STOP.
    telemetry = {
        "stop_reason": "USER_STOP_AND_MODEL_EOS",
        "stop_reason_source": "guarded_grpo_trainer_v1",
        "stop_flags": [], "model_ended": True, "model_eos_observed": True,
        "completion_token_budget_exhausted": False, "context_limit_reached": False,
        "tool_iteration_limit_reached": False, "unresolved_tool_call": False,
        "framework_loop_abnormal_end": False, "prompt_tokens": 100,
        "completion_tokens": 40, "model_tokens_retained": 30,
        "observation_tokens_retained": 10, "model_completion_truncated": False,
        "model_completion_truncation_source": "guarded_grpo_trainer_v1",
    }
    env._set_trainer_completion_telemetry(telemetry)
    env._require_transport_complete = True
    assert env.get_reward() == 1.0
    assert env._episode_protocol_violations == []


def test_post_stop_rejection_precedes_budget_exhaustion(make_environment):
    env = make_environment()
    env.respond_to_user("Goodbye.")
    env._tool_counter = env._max_tool_calls
    env._customer_turns = env._max_customer_turns
    before = snapshot(env)
    for call in (env.list_all_product_types, lambda: env.respond_to_user("Continue.")):
        with pytest.raises(RuntimeError, match="EPISODE_ALREADY_TERMINATED"):
            call()
    assert snapshot(env) == before


@pytest.mark.parametrize("budget_exhausted", [False, True])
@pytest.mark.parametrize("name", ["respond_to_user", "list_all_product_types"])
def test_sampling_observer_preserves_protocol_error_classification(
    make_environment, budget_exhausted, name,
):
    from src.training.rollout_diagnostics import GuardedTrajectoryTrace, make_sampling_trainer

    env = make_environment()
    env.respond_to_user("Goodbye.")
    if budget_exhausted:
        env._tool_counter = env._max_tool_calls
        env._customer_turns = env._max_customer_turns
    before = snapshot(env)
    events = []
    trace = GuardedTrajectoryTrace(20, 200, events.append)
    trace.start([[1]])
    trace.generated([0], [[1]], [[5, 99]], 99)

    class ToolLoopDouble:
        """Only emulate native TRL's exception-to-tool-response behavior."""
        def __init__(self):
            self.environments = [env]
            self._sync_tool_dicts = [{name: getattr(env, name)}]
            self._async_tool_dicts = [{}]
            self._budget_trace = trace

        def _tool_call_loop(self):
            arguments = {"message": "Continue."} if name == "respond_to_user" else {}
            try:
                self._sync_tool_dicts[0][name](**arguments)
            except Exception as exc:
                return {"role": "tool", "content": str(exc)}
            pytest.fail("The terminated episode must reject the tool call")

    trainer = make_sampling_trainer(ToolLoopDouble)()
    bindings = trainer._sync_tool_dicts
    response = trainer._tool_call_loop()
    assert "EPISODE_ALREADY_TERMINATED" in response["content"]
    assert trainer._sync_tool_dicts is bindings
    error_event = next(e for e in events if e["event"] == "tool_error")
    assert error_event["code"] == "EPISODE_ALREADY_TERMINATED"
    assert error_event["category"] == "MODEL_PROTOCOL"
    assert error_event["retryable"] is False
    assert snapshot(env) == before
    assert env._episode_protocol_violations[0]["operation"] == name

    # A received rejection followed by normal EOS is complete transport, but
    # the protocol violation remains explicitly recorded above and in exports.
    trace.suffix([20, 21])
    prompt = [1, 5, 99, 20, 21]
    indices = trace.bind_generation([prompt])
    trace.generated(indices, [prompt], [[6, 99]], 99)
    report = trace.summarize(
        ([[1]], [[5, 99, 20, 21, 6, 99]], [[1, 1, 0, 0, 1, 1]],
         [[{"role": "assistant", "content": "Goodbye."}]]),
        [env], SimpleNamespace(eos_token_id=99), 32,
    )[0]
    assert report["stop_reason"] == "USER_STOP_AND_MODEL_EOS"
    assert report["stop_flags"] == []
    assert report["framework_loop_abnormal_end"] is False
    assert report["unresolved_tool_call"] is False
