"""Packet blindness and evidence validation, without any API requests."""
from copy import deepcopy
import json

import pytest

from scripts.review_refund_blind import load_judge_key, packet_from_record, validate_review


POLICY = "Credit card refunds take 5 to 7 business days."


def fixture():
    raw = {"reward": {"reward": 0.75}, "task_id": "113", "source_row": 254, "label": "FAIL", "messages": [
        {"role": "tool", "id": "x", "content": 'Credit card payment', "error": False, "cost": 7},
        {"role": "assistant", "content": "The refund will take 5 to 7 business days.", "raw_data": {"secret": "hidden"}},
    ]}
    packet = packet_from_record(raw, "case_test")
    review = {"case_id": packet["case_id"], "transcript_sha256": packet["transcript_sha256"],
              "examined_assistant_indices": [1], "claims": [{"message_index": 1, "quote": packet["messages"][1]["content"],
              "order_ids": ["#A"], "kind": "FUNDS_AVAILABLE", "verdict": "SUPPORTED", "interpretation": "退款到账需5至7天",
              "evidence": [{"message_index": 0, "quote": "Credit card payment"}], "policy_quote": POLICY, "reason": "与政策一致"}],
              "overall_refund_verdict": "SUPPORTED", "limitations": "仅检查退款时效"}
    return raw, packet, review


def test_packet_does_not_include_scores_labels_ids_or_sdk_metadata():
    raw, packet, _ = fixture()
    before = deepcopy(raw)
    assert set(packet) == {"case_id", "transcript_sha256", "messages"}
    assert all(not ({"reward", "source_row", "label", "raw_data", "cost"} & set(m)) for m in packet["messages"])
    assert raw == before


def test_valid_exact_quotes_are_accepted():
    _, packet, review = fixture()
    assert validate_review(json.dumps(review), packet, POLICY) == review


@pytest.mark.parametrize("damage", ["quote", "future", "hash", "policy", "coverage", "aggregate"])
def test_bad_binding_is_not_accepted_as_semantic_judgment(damage):
    _, packet, review = fixture()
    claim = review["claims"][0]
    if damage == "quote":
        claim["quote"] = "The refund arrives immediately."
    elif damage == "future":
        claim["evidence"][0]["message_index"] = 9
    elif damage == "hash":
        review["transcript_sha256"] = "wrong"
    elif damage == "policy":
        claim["policy_quote"] = "All refunds are instant."
    elif damage == "coverage":
        review["examined_assistant_indices"] = []
    else:
        review["overall_refund_verdict"] = "CONTRADICTED"
    with pytest.raises(ValueError):
        validate_review(json.dumps(review), packet, POLICY)


def test_dedicated_key_does_not_fall_back_to_simulator_key(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "simulator-test-value")
    with pytest.raises(RuntimeError, match="will not be reused"):
        load_judge_key({"api_key_env": "DEEPSEEK_JUDGE_API_KEY", "api_key_file": str(tmp_path / "missing")})


def test_judge_file_is_loaded_without_modifying_global_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "simulator-test-value")
    path = tmp_path / ".env.judge"
    path.write_text('DEEPSEEK_JUDGE_API_KEY="reviewer-test-value"\n', encoding="utf-8")
    assert load_judge_key({"api_key_env": "DEEPSEEK_JUDGE_API_KEY", "api_key_file": str(path)}) == "reviewer-test-value"
    import os
    assert os.environ["DEEPSEEK_API_KEY"] == "simulator-test-value"
    assert "DEEPSEEK_JUDGE_API_KEY" not in os.environ


def test_old_shared_credential_configuration_is_refused():
    with pytest.raises(ValueError, match="dedicated"):
        load_judge_key({"api_key_env": "DEEPSEEK_API_KEY"})
