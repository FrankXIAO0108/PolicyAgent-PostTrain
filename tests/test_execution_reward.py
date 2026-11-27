from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from src.evaluation.execution_reward import VERSION, AUTH_VERSION
from src.evaluation.staged_reward_shadow import score_rollout
from src.rl.retail_agentic_env import _tool_trace, tiered_terminal_process_reward, load_reward_config


def fixture():
    spec = {"reward_policy": VERSION, "reward": {"composition_mode": VERSION},
            "confirmation_diagnostic_version": AUTH_VERSION,
            "tasks": {"x": {"identity_link": {"required_user_id": "u", "required_order_ids": ["#A"]},
                            "required_write_action_ids": ["a"], "execution_contract": {"cancel_order_ids": ["#A"]}}}}
    messages = []
    def call(name, args, result):
        ident = str(len(messages))
        messages.extend([{"role": "assistant", "tool_calls": [{"id": ident, "name": name, "arguments": args}]},
                         {"role": "tool", "id": ident, "error": False, "content": result if isinstance(result, str) else json.dumps(result)}])
    call("find_user_id_by_email", {"email": "u@example.com"}, "u")
    call("get_user_details", {"user_id": "u"}, {"user_id": "u", "orders": ["#A"]})
    call("get_order_details", {"order_id": "#A"}, {"user_id": "u", "order_id": "#A", "status": "pending"})
    messages.extend([{"role": "assistant", "content": "Please confirm cancelling #A, reason ordered by mistake."},
                     {"role": "user", "content": "Yes, please cancel it."}])
    call("cancel_pending_order", {"order_id": "#A", "reason": "ordered by mistake"},
         {"user_id": "u", "order_id": "#A", "status": "cancelled"})
    messages.extend([{"role": "assistant", "content": "Done."}, {"role": "user", "content": "Thanks. ###STOP###"}])
    raw = {"task_id": "x", "messages": messages, "evidence_sha256": "test"}
    evidence = {"task_id": "x", "evidence_sha256": "test", "terminal_evaluator": {
        "user_stopped": True, "tau2": {"environment": {"db_check": {"db_reward": 1}}, "communication": {}},
        "action_progress": {"matches": [{"action_id": "a", "name": "cancel_pending_order", "matched": True, "matched_call_index": 3}]}}}
    return raw, evidence, spec


def objects(messages):
    return [SimpleNamespace(**{**m, "tool_calls": [SimpleNamespace(**c) for c in m.get("tool_calls") or []]}) for m in messages]


def score(raw, evidence, spec):
    evidence["tool_trace"] = _tool_trace(objects(raw["messages"]))
    return score_rollout(raw, evidence, spec)


def test_correct_execution_and_actual_online_adapter_match(monkeypatch):
    r, e, s = fixture()
    offline = score(r, e, s)
    online = tiered_terminal_process_reward(task_id="x", messages=objects(r["messages"]),
        action_progress=e["terminal_evaluator"]["action_progress"],
        environment_payload=e["terminal_evaluator"]["tau2"]["environment"], communication_payload={},
        environment_state_reward=1, user_stopped=True, completion={}, staged_reward_spec=s)
    assert online == offline
    assert online["staged_reward"] == 1
    assert online["communication_used_as_reward"] is False
    monkeypatch.setenv("POLICYAGENT_REWARD_CONFIG_JSON", json.dumps({
        "process_reward_mode": "tiered_terminal_process_v2", "environment_state_action_progress_gate": "none",
        "staged_reward_spec": s, "confirmation_signal_used_as_reward": True}))
    reward = load_reward_config()
    assert reward["staged_reward_spec"] == s


@pytest.mark.parametrize("text", ["", "The refund is", "Immediate refund of $999999.", "退款已经到账。", "Order #B cancelled."])
def test_free_reply_quality_cannot_change_execution_score(text):
    r, e, s = fixture()
    r["messages"][-2]["content"] = text
    e["terminal_evaluator"]["tau2"]["communication"] = {"reward": 0, "communicate_checks": [{"passed": False}]}
    e["terminal_evaluator"]["reward"] = 0.123  # saved historical aggregate is not DB reward
    assert score(r, e, s)["staged_reward"] == 1


@pytest.mark.parametrize("reply", ["No, don't cancel.", "Yes, if it is free.", "I accidentally bought it twice.", "Maybe."])
def test_unresolved_or_revoked_consent_never_gets_positive_reward(reply):
    r, e, s = fixture()
    r["messages"][7]["content"] = reply
    result = score(r, e, s)
    assert result["staged_reward"] == 0
    assert not result["strict_reward"]["optimization_eligible"]


def test_parameter_change_cannot_reuse_old_consent():
    r, e, s = fixture()
    r["messages"][8]["tool_calls"][0]["arguments"]["reason"] = "no longer needed"
    assert score(r, e, s)["strict_reward"]["verdict"] == "REVIEW"


def test_late_consent_cannot_authorize_prior_write():
    r, e, s = fixture()
    r["messages"].insert(10, r["messages"].pop(7))
    assert score(r, e, s)["staged_reward"] == 0


@pytest.mark.parametrize("change", ["duplicate_result", "missing_result", "wrong_result_id", "result_before_call", "wrong_result_order", "missing_db"])
def test_corrupt_evidence_blocks_optimization(change):
    r, e, s = fixture()
    if change == "duplicate_result":
        r["messages"].append(deepcopy(r["messages"][9]))
    elif change == "missing_result":
        r["messages"].pop(9)
    elif change == "wrong_result_id":
        r["messages"][9]["id"] = "unknown"
    elif change == "result_before_call":
        r["messages"][8], r["messages"][9] = r["messages"][9], r["messages"][8]
    elif change == "wrong_result_order":
        r["messages"][9]["content"] = r["messages"][9]["content"].replace("#A", "#B")
    else:
        e["terminal_evaluator"]["tau2"]["environment"]["db_check"] = None
    result = score(r, e, s)
    assert result["strict_reward"]["verdict"] == "ERROR"
    assert not result["strict_reward"]["optimization_eligible"]


@pytest.mark.parametrize("status", ["delivered", "cancelled"])
def test_nonpending_write_attempt_is_a_proven_failure(status):
    r, e, s = fixture()
    r["messages"][5]["content"] = r["messages"][5]["content"].replace("pending", status)
    result = score(r, e, s)
    assert result["strict_reward"]["verdict"] == "FAIL"
    assert result["staged_reward"] == 0


def test_final_database_failure_cannot_be_overridden_by_successful_tool():
    r, e, s = fixture()
    e["terminal_evaluator"]["tau2"]["environment"]["db_check"]["db_reward"] = 0
    assert score(r, e, s)["staged_reward"] == 0


def test_missing_required_action_and_early_stop_are_negative():
    r, e, s = fixture()
    e["terminal_evaluator"]["action_progress"]["matches"][0]["matched"] = False
    e["terminal_evaluator"]["user_stopped"] = False
    result = score(r, e, s)
    assert result["strict_reward"]["verdict"] == "FAIL"


def test_duplicate_write_is_negative_even_if_database_goal_passes():
    r, e, s = fixture()
    more = deepcopy(r["messages"][8:10])
    more[0]["tool_calls"][0]["id"] = more[1]["id"] = "repeat"
    r["messages"][10:10] = more
    result = score(r, e, s)
    assert result["strict_reward"]["verdict"] == "FAIL"
    assert result["repeated_call_count"] == 1


def test_language_reward_cannot_silently_reenter_contract():
    r, e, s = fixture()
    s["tasks"]["x"]["post_write_receipt"] = {}
    with pytest.raises(ValueError, match="Language reward"):
        score(r, e, s)


def test_new_policy_blocks_uncertain_whole_group_before_advantages(tmp_path, monkeypatch):
    from src.evaluation.cancellation_reward import prepare_rule_group
    monkeypatch.setenv("POLICYAGENT_ROLLOUT_LOG", str(tmp_path / "raw.jsonl"))
    class Env:
        _reward_config = {"staged_reward_spec": {"reward_policy": VERSION}}
        _last_reward_info = {"strict_reward": {"optimization_eligible": False}}
        def get_reward(self):
            return 0.0
    with pytest.raises(RuntimeError, match="before advantage"):
        prepare_rule_group([Env()] * 4, ([[1]]*4, [[2]]*4, [[1]]*4, [[]]*4), optimizer_step=0, group_index=0)
    assert json.loads(next(tmp_path.glob("*.decision.json")).read_text())["whole_group_preserved"]
