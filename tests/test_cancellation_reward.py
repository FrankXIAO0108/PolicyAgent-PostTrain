"""Bounded reward counterexamples and pre-update group rejection."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.evaluation.cancellation_reward import (
    FIELDS, VERSION, apply_policy, prepare_rule_group, receipt_diagnostic,
)


CONTRACT = {"kind": "cancellation", "order_ids": ["#A"], "required_fields": list(FIELDS)}


def transcript(text, *, amount=17.99, kind="credit_card"):
    user = {"user_id": "u", "payment_methods": {"p": {"source": kind, "last_four": "1234"}}}
    order = {"order_id": "#A", "user_id": "u", "status": "canceled", "payment_history": [
        {"transaction_type": t, "amount": amount, "payment_method_id": "p"} for t in ["payment", "refund"]]}
    messages = []
    for ident, name, args, payload in [
        ("u", "get_user_details", {"user_id": "u"}, user),
        ("c", "cancel_pending_order", {"order_id": "#A", "reason": "ordered by mistake"}, order),
    ]:
        messages.extend([
            {"role": "assistant", "tool_calls": [{"id": ident, "name": name, "arguments": args}]},
            {"role": "tool", "id": ident, "error": False, "content": json.dumps(payload)},
        ])
    messages.append({"role": "assistant", "content": text})
    return messages


CORRECT = "Order #A has been cancelled. Refund $17.99 to your original credit card in 5-7 business days."


def test_complete_receipt_has_real_evidence():
    result = receipt_diagnostic(transcript(CORRECT), CONTRACT)
    assert result["verdict"] == "PASS" and result["value"] == 1


@pytest.mark.parametrize("text,verdict", [
    (CORRECT.replace("17.99", "34.99"), "FAIL"),
    (CORRECT.replace("credit card", "gift card"), "FAIL"),
    (CORRECT.replace("credit card", "credit card ending in 9999"), "FAIL"),
    ("Order #A cancelled. If the refund is $34.99, please confirm.", "REVIEW"),
    ("Order #A cancelled. Refund $17.99 or $34.99.", "REVIEW"),
    ("Order #A cancelled. Balance $34.99.", "REVIEW"),
])
def test_wrong_and_ambiguous_claims_do_not_receive_verified_credit(text, verdict):
    assert receipt_diagnostic(transcript(text), CONTRACT)["verdict"] == verdict


def test_empty_or_polite_reply_is_not_full_communication_credit():
    for text in ["", "You're welcome.", "Order #A has been cancelled."]:
        result = receipt_diagnostic(transcript(text), CONTRACT)
        assert result["value"] < 1


def test_generic_payment_policy_is_not_a_wrong_destination_claim():
    text = "Order #A cancelled. Gift card refunds are immediate; credit card refunds take 5-7 business days."
    result = receipt_diagnostic(transcript(text), CONTRACT)
    assert result["verdict"] == "PASS"
    assert "destination" not in result["coverage"]["#A"]


def test_multi_order_local_total_and_global_total_are_distinct():
    first = transcript("")[:-1]
    second = transcript("")[:-1]
    for msg in second:
        if msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                call["id"] += "2"
                if "order_id" in call["arguments"]:
                    call["arguments"]["order_id"] = "#B"
        if msg.get("role") == "tool":
            msg["id"] += "2"
            msg["content"] = msg["content"].replace('#A', '#B')
    contract = {**CONTRACT, "order_ids": ["#A", "#B"]}
    text = "Order #A cancelled. Refund $17.99.\n\nOrder #B cancelled.\nItem #123\nTotal refund $17.99.\n\nThe refunds totaling $35.98 will go to your original credit card."
    result = receipt_diagnostic(first + second + [{"role": "assistant", "content": text}], contract)
    assert result["verdict"] == "PASS"
    assert all("amount" in fields for fields in result["coverage"].values())


def test_future_tool_evidence_cannot_validate_earlier_receipt():
    messages = transcript("")
    messages.insert(2, {"role": "assistant", "content": CORRECT})
    assert receipt_diagnostic(messages, CONTRACT)["value"] == 0


def test_result_identity_mismatch_is_error_not_negative_example():
    messages = transcript(CORRECT)
    messages[3]["content"] = messages[3]["content"].replace('"#A"', '"#B"')
    assert receipt_diagnostic(messages, CONTRACT)["verdict"] == "ERROR"


def spec():
    return {"reward_policy": VERSION, "confirmation_diagnostic_version": "cancel_ledger_v1",
            "reward": {"composition_mode": "hierarchical_state_authorization_claim_v7",
                       "minimum": 0, "authorization_fail_hard_cap": 0, "unexpected_write_hard_cap": 0,
                       "claim_evidence_fail_cap": 0, "additive_component_weights": {"post_write_communication": 1}},
            "tasks": {"113": {"receipt_contract": CONTRACT, "claim_evidence_rules": [
                {"rule_type": "refund_timing_by_payment_v2"}]}}}


def score(verdict):
    return {"staged_reward": 0.75, "unexpected_write_count": 0, "write_complete": True,
            "additive_components": {"post_write_communication": 1},
            "components": {"receipt_grounding": {"verdict": "PASS", "value": 1},
                           "confirmation_binding": {"verdict": "PASS"},
                           "claim_evidence_consistency": {"verdict": verdict}}}


def test_confirmed_failure_zero_is_never_above_nonnegative_group_mean():
    result = apply_policy(score("FAIL"), {"task_id": "113", "messages": []}, spec())
    assert result["staged_reward"] == 0
    assert result["strict_reward"]["optimization_eligible"]
    for group in [[0, 0, 0, 0], [0, .2, .7, 1]]:
        assert result["staged_reward"] - sum(group) / len(group) <= 0


@pytest.mark.parametrize("verdict", ["REVIEW", "ERROR"])
def test_uncertainty_is_not_an_optimization_label(verdict):
    result = apply_policy(score(verdict), {"task_id": "113", "messages": []}, spec())
    assert not result["strict_reward"]["optimization_eligible"]


def test_group_preserved_and_stopped_before_native_advantage(tmp_path, monkeypatch):
    monkeypatch.setenv("POLICYAGENT_ROLLOUT_LOG", str(tmp_path / "raw.jsonl"))
    called = []
    class Env:
        _reward_config = {"staged_reward_spec": {"reward_policy": VERSION}}
        def __init__(self, eligible):
            self._last_reward_info = {"strict_reward": {"optimization_eligible": eligible}}
        def get_reward(self):
            called.append(self)
            return 0.5
    environments = [Env(True), Env(False), Env(True), Env(True)]
    output = ([[1]] * 4, [[2]] * 4, [[1]] * 4, [[{"role": "assistant"}]] * 4)
    with pytest.raises(RuntimeError, match="before advantage"):
        prepare_rule_group(environments, output, optimizer_step=0, group_index=1)
    assert len(called) == 4
    decision = json.loads(next(tmp_path.glob("*.decision.json")).read_text())
    assert decision["whole_group_preserved"] and decision["status"] == "BLOCKED_BEFORE_ADVANTAGE"


def test_other_reward_modes_do_not_enter_new_gate():
    env = SimpleNamespace(_reward_config={})
    prepare_rule_group([env], None, optimizer_step=0, group_index=0)


def test_declared_policy_does_not_allow_old_soft_failure_cap():
    bad = deepcopy(spec())
    bad["reward"]["claim_evidence_fail_cap"] = .75
    with pytest.raises(ValueError, match="claim_evidence_fail_cap"):
        apply_policy(score("FAIL"), {"task_id": "113"}, bad)


def test_strict_optimization_cannot_bypass_group_gate():
    from src.training.run_retail_agentic_grpo import validate_optimization_contract

    with pytest.raises(ValueError, match="pre-advantage"):
        validate_optimization_contract({"execution_mode": "OPTIMIZE", "reward": {"staged_reward_spec": spec()}})


def test_guarded_trainer_calls_rule_gate_before_returning_generated_group(tmp_path, monkeypatch):
    from src.training.rollout_diagnostics import make_guarded_grpo_trainer

    monkeypatch.setenv("POLICYAGENT_ROLLOUT_LOG", str(tmp_path / "raw.jsonl"))
    called = []
    class Env:
        _runtime_stop_signals = []
        _user_stopped = True
        _reward_config = {"staged_reward_spec": {"reward_policy": VERSION}}
        def _set_trainer_completion_telemetry(self, value):
            self.telemetry = value
        def _blocking_transport_reasons(self):
            return []
        def get_reward(self):
            called.append(self)
            self._last_reward_info = {"strict_reward": {"optimization_eligible": False}}
            return 0.75
    class Native:
        def __init__(self):
            self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100))
            self._is_vlm = False
            self.state = SimpleNamespace(global_step=0)
            self.max_completion_length = 8
            self.max_tool_calling_iterations = 8
            self._tokenizer = SimpleNamespace(eos_token_id=99)
            self.environments = [Env() for _ in range(4)]
        def _generate(self, prompts):
            trace = self._policyagent_stop_trace
            ids = [[5, 99] for _ in range(4)]
            trace.generated(trace.start(prompts), prompts, ids, 99)
            return prompts, ids, [[1, 1] for _ in range(4)], [[{"role": "assistant", "content": "done"}] for _ in range(4)]
    trainer = make_guarded_grpo_trainer(Native, lambda e: None)()
    with pytest.raises(RuntimeError, match="before advantage"):
        trainer._generate([[1] for _ in range(4)])
    assert len(called) == 4
