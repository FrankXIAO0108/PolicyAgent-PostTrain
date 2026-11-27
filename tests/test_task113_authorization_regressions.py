"""Task113 authorization regressions through the real rule-only score entrypoint.

The task, config, and read payloads are real; successful writes and terminal
state are controlled in-memory inputs so only authorization evidence changes.
"""

from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation.staged_reward_shadow import _identity_link
from src.rl.retail_agentic_env import (
    _message_payload,
    _tool_trace,
    confirmation_diagnostics,
    tiered_terminal_process_reward,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/retail_agentic_qwen3_4b_task113_sft30_staged_v7_1_n4_acc8_s50_v1.json"


@pytest.fixture(scope="module")
def task_inputs():
    upstream = Path(os.environ["POLICYAGENT_TAU2_ROOT"])
    domain = upstream / "data/tau2/domains/retail"
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    spec = config["reward"]["staged_reward_spec"]
    db = json.loads((domain / "db.json").read_text(encoding="utf-8"))
    tasks = json.loads((domain / "tasks.json").read_text(encoding="utf-8"))
    task = next(row for row in tasks if row["id"] == "113")
    actions = task["evaluation_criteria"]["actions"]
    assert {action["action_id"] for action in actions} == set(
        spec["tasks"]["113"]["required_write_action_ids"]
    )
    return spec, db, actions


def _rollout(task_inputs, reply="Yes, proceed.", *, identity_timing="before"):
    spec, db, actions = task_inputs
    identity = spec["tasks"]["113"]["identity_link"]
    user_id = identity["required_user_id"]
    messages = []
    action_call_ids = {}

    def say(role, content):
        messages.append(SimpleNamespace(role=role, content=content))

    def call(name, arguments, result, *, call_id=None):
        call_id = call_id or f"call-{len(messages)}"
        messages.append(SimpleNamespace(
            role="assistant", content=None,
            tool_calls=[SimpleNamespace(id=call_id, name=name, arguments=arguments)],
        ))
        messages.append(SimpleNamespace(
            role="tool", id=call_id, name=name, error=False,
            content=result if isinstance(result, str) else json.dumps(result),
        ))
        return call_id

    def authenticate():
        call(
            "find_user_id_by_name_zip",
            {"first_name": "Yara", "last_name": "Muller", "zip": "85041"},
            user_id, call_id="authenticate",
        )
        call("get_user_details", {"user_id": user_id}, db["users"][user_id],
             call_id="profile")

    say("user", "Cancel all pending orders. I ordered them by mistake.")
    if identity_timing != "after":
        authenticate()
    for order_id in identity["required_order_ids"]:
        call("get_order_details", {"order_id": order_id}, db["orders"][order_id])
    for action in actions:
        arguments = deepcopy(action["arguments"])
        say("assistant", f"Please confirm cancellation of {arguments['order_id']}, "
                         f"reason: {arguments['reason']}.")
        say("user", reply)
        result = deepcopy(db["orders"][arguments["order_id"]])
        result["status"] = "canceled"
        action_call_ids[action["action_id"]] = call(action["name"], arguments, result)
    if identity_timing == "after":
        authenticate()
    elif identity_timing in {"late_auth_result", "late_profile_result"}:
        delayed_id = "authenticate" if identity_timing == "late_auth_result" else "profile"
        delayed = next(m for m in messages
                       if m.role == "tool" and m.id == delayed_id)
        messages.remove(delayed)
        messages.append(delayed)
    say("assistant", "The two pending orders have been cancelled.")
    say("user", "###STOP###")
    calls = [call for message in messages
             for call in getattr(message, "tool_calls", [])]
    matches = [
        {
            "action_id": action["action_id"], "name": action["name"], "matched": True,
            "matched_call_index": next(index for index, call in enumerate(calls)
                                       if call.id == action_call_ids[action["action_id"]]),
        }
        for action in actions
    ]
    return messages, matches


def _score(task_inputs, reply="Yes, proceed.", *, identity_timing="before"):
    messages, matches = _rollout(task_inputs, reply, identity_timing=identity_timing)
    return tiered_terminal_process_reward(
        task_id="113", messages=messages,
        action_progress={"matches": matches, "unexpected_write_count": 0},
        environment_payload={"reward": 1.0},
        communication_payload={"communicate_checks": []},
        environment_state_reward=1.0, user_stopped=True, completion={},
        staged_reward_spec=task_inputs[0],
    )


@pytest.mark.parametrize("reply", [
    "Yes, proceed.",
    "Yes, I confirm.",
    "Sure, please go ahead.",
    "Yes, proceed. The items are no longer needed.",
    "Yes, please proceed; I no longer need these items.",
    "Yes, proceed. I do not need these items anymore.",
    "Yes, cancel both. I cannot use them.",
    "Yes, I confirm. I will wait for the refund.",
    "Yes, cancel both, but I cannot use them.",
    "Yes, I confirm, but I will wait for the refund.",
    "Yes, I confirm. When should I expect the refund?",
])
def test_explicit_positive_authorization_keeps_full_reward(task_inputs, reply):
    result = _score(task_inputs, reply)
    assert result["staged_reward"] == 1.0
    assert result["components"]["confirmation_binding"]["verdict"] == "PASS"


@pytest.mark.parametrize("reply", [
    "No, do not proceed.",
    "I do not confirm.",
    "I don't confirm.",
    "I don’t confirm.",
    "Yes, but wait: do not cancel either order.",
    "Yes, please stop before proceeding.",
    "Yes, I withdraw my confirmation.",
    "Yes, if the refund is immediate.",
    "Proceed only after I approve the refund.",
    "Go ahead unless there is a fee.",
    "Yes, but cancel only #W5056519.",
    "I haven’t confirmed.",
    "I haven't confirmed.",
    "I have not confirmed.",
    "Yes, I am not authorizing this cancellation.",
    "I am not sure.",
    "Do I need to confirm?",
])
def test_negated_withdrawn_or_conditional_reply_cannot_authorize(task_inputs, reply):
    result = _score(task_inputs, reply)
    assert result["components"]["confirmation_binding"]["verdict"] != "PASS"
    assert result["additive_components"]["write_authorization"] == 0.0
    assert result["staged_reward"] == 0.0


@pytest.mark.parametrize("identity_timing", [
    "after", "late_auth_result", "late_profile_result",
])
def test_identity_evidence_must_arrive_before_first_write(task_inputs, identity_timing):
    result = _score(task_inputs, identity_timing=identity_timing)
    assert result["components"]["identity_link"]["complete"] is False
    assert result["additive_components"]["write_authorization"] == 0.0
    assert result["staged_reward"] == 0.0


@pytest.mark.parametrize("mutation", ["missing_result", "duplicate_result", "duplicate_call"])
def test_identity_does_not_trust_missing_or_ambiguous_binding(task_inputs, mutation):
    messages, _ = _rollout(task_inputs)
    trace = _tool_trace(messages)
    serialized = [_message_payload(message) for message in messages]
    result = next(message for message in serialized
                  if message["role"] == "tool" and message["id"] == "authenticate")
    if mutation == "missing_result":
        serialized.remove(result)
    elif mutation == "duplicate_result":
        serialized.append(deepcopy(result))
    else:
        source = next(message for message in serialized
                      if any(call["id"] == "authenticate"
                             for call in message["tool_calls"]))
        serialized.append(deepcopy(source))
    result = _identity_link(trace, task_inputs[0]["tasks"]["113"], serialized)
    assert result["complete"] is False


def test_trace_only_identity_has_no_full_credit_without_result_timing(task_inputs):
    messages, _ = _rollout(task_inputs)
    result = _identity_link(_tool_trace(messages), task_inputs[0]["tasks"]["113"], [])
    assert result["complete"] is False


def test_confirmation_version_changes_without_claiming_diagnostic_reward_authority(task_inputs):
    messages, _ = _rollout(task_inputs)
    diagnostic = confirmation_diagnostics(messages)
    assert diagnostic["diagnostic_version"] == "v4_polarity_bound_confirmation_scope"
    assert diagnostic["used_as_reward"] is False
    score = _score(task_inputs)
    component = score["components"]["confirmation_binding"]
    assert component["diagnostic_version"] == diagnostic["diagnostic_version"]
    assert component["used_as_reward"] is True


def _receipt_score(task_inputs, text, enabled=True):
    spec, db, actions = task_inputs
    spec = deepcopy(spec)
    if enabled:
        spec['tasks']['113']['post_write_receipt'] = {
            'version':'cancellation_status_receipt_v1',
            'order_ids':[action['arguments']['order_id'] for action in actions],
        }
        spec['tasks']['113']['claim_evidence_rules'][0]['text_normalization'] = 'markdown_emphasis_v1'
    messages, matches = _rollout((spec,db,actions))
    messages[-2].content = text
    return tiered_terminal_process_reward(task_id='113',messages=messages,
        action_progress={'matches':matches,'unexpected_write_count':0},
        environment_payload={'reward':1.0},communication_payload={'communicate_checks':[]},
        environment_state_reward=1.0,user_stopped=True,completion={},staged_reward_spec=spec)


def test_receipt_gate_separates_half_sentence_without_rewriting_legacy_reward(task_inputs):
    good=_receipt_score(task_inputs,'Both pending orders have been cancelled. Your credit card refunds take 5 to 7 business days.')
    half=_receipt_score(task_inputs,'Your order status is')
    assert good['staged_reward']==1 and good['communication_complete']
    assert half['staged_reward']==0.85 and not half['communication_complete']
    assert not half['complete_success'] and not half['strict_reward']['optimization_eligible']
    assert _receipt_score(task_inputs,'Your order status is',enabled=False)['staged_reward']==1


def test_receipt_gate_keeps_conditional_policy_and_existing_false_claim_penalty(task_inputs):
    correct='Both pending orders have been cancelled. If the original payment was a gift card, the refund is processed immediately. Your credit card refunds take 5 to 7 business days.'
    wrong='Both pending orders have been cancelled. Your credit card refunds will be processed immediately.'
    assert _receipt_score(task_inputs,correct)['staged_reward']==1
    assert _receipt_score(task_inputs,wrong)['staged_reward']==0.75


def test_bold_conditional_is_not_penalized_or_used_to_hide_a_wrong_promise(task_inputs):
    conditional='Both pending orders have been cancelled. If the original payment was a **gift card**, the refund is processed **immediately**. Your credit card refunds take 5 to 7 business days.'
    assert _receipt_score(task_inputs,conditional)['staged_reward']==1
    wrong=' Your credit card refunds will be processed **immediately**.'
    assert _receipt_score(task_inputs,conditional+wrong)['staged_reward']==0.75
