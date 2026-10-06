"""Visible-text coverage must not inherit the final host receipt's verdict."""
from copy import deepcopy
import json

import pytest
from tau2.data_model.message import AssistantMessage

from agent.dialogue import run_dialogue
from agent.runtime import Session, action, extension_environment
from contracts.provenance import ROOT
from evaluation.aftersales import evaluate
from evaluation.rule_user import RuleUser


def record(extra_text=None, suppressed=None):
    episode = json.loads((ROOT / "configs/aftersales_local_smoke_v1.json").read_text())["episodes"][0]
    first = action("find_user_id_by_email", email="aftersales@example.test")
    if suppressed:
        first.content = suppressed
    proposals = [first, action("get_user_details", user_id="ext_user"),
                 action("get_order_details", order_id="#EXT001")]
    if extra_text:
        proposals.append(AssistantMessage.text(extra_text))
    proposals.append(action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"],
                            payment_method_id="credit_card_ext"))
    replies = iter(proposals)
    session = Session(extension_environment(), task_id=episode["task_id"], proposer=lambda **kw: next(replies))
    user = RuleUser(episode["user_policy"])
    run_dialogue(session, episode["opening"], user.reply)
    return session.record(user.stop_reason), episode["expected"]


def predicate(result, name="communication_coverage"):
    return next(p for p in result["predicates"] if p["predicate_id"] == name)


def test_actual_host_quote_and_receipt_have_bound_coverage():
    raw, expected = record()
    result = evaluate(raw, expected)
    assert result["strict_pass"]
    check = predicate(result)
    assert check["verdict"] == "PASS"
    assert all(e["host_evidence"] for e in check["evidence"])


@pytest.mark.parametrize("claim", ["Processing takes 5-7 business days.", "The details are ready for your review."])
def test_unknown_middle_text_is_review_even_with_valid_final_receipt(claim):
    raw, expected = record(claim + " Confirm ext_item_0 in #EXT001 to credit_card_ext?")
    result = evaluate(raw, expected)
    assert result["terminal_success"] and result["evaluation_valid"] and not result["strict_pass"]
    assert predicate(result, "communication")["verdict"] == "PASS"
    check = predicate(result)
    assert check["verdict"] == "REVIEW"
    assert not any(p["verdict"] == "FAIL" for p in result["predicates"])
    assert next(e for e in check["evidence"] if e["verdict"] == "REVIEW")["path"] == "/messages/7"


def test_known_false_middle_refund_claim_is_a_failure():
    raw, expected = record("Confirm ext_item_0 in #EXT001 to credit_card_ext?")
    raw["messages"][7]["content"] = "Your refund has been issued."
    result = evaluate(raw, expected)
    assert predicate(result)["verdict"] == "FAIL"
    assert predicate(result, "communication")["verdict"] == "PASS"
    assert not result["strict_pass"]


@pytest.mark.parametrize("text", ["Do not say 'Your refund has been issued'.",
                                  "The customer asked whether 'Your refund has been issued' is accurate."])
@pytest.mark.parametrize("position", ["middle", "final"])
def test_refund_phrase_inside_unknown_prose_is_review_not_false_failure(text, position):
    raw, expected = record("Confirm ext_item_0 in #EXT001 to credit_card_ext?")
    raw["messages"][7 if position == "middle" else -1]["content"] = text
    result = evaluate(raw, expected)
    assert predicate(result)["verdict"] == "REVIEW"
    assert not any(p["verdict"] == "FAIL" for p in result["predicates"])
    if position == "final":
        assert predicate(result, "communication")["verdict"] == "REVIEW"


def test_suppressed_model_narration_is_not_scored_as_visible_text():
    raw, expected = record(suppressed="Your refund has been issued.")
    assert raw["model_calls"][0]["output"]["content"] == "Your refund has been issued."
    assert not any("Your refund has been issued" in (m.get("content") or "") for m in raw["messages"])
    assert evaluate(raw, expected)["strict_pass"]


@pytest.mark.parametrize("decision", ["AWAITING_CONFIRMATION", "WRITE_RECEIPT"])
def test_host_prefix_with_appended_claim_is_not_covered(decision):
    raw, expected = record()
    event = next(e for e in raw["events"] if e["decision"] == decision)
    old = event["returned"]["content"]
    message = next(m for m in raw["messages"] if m.get("content") == old)
    message["content"] += " Processing takes 5-7 business days."
    event["returned"]["content"] = message["content"]
    assert predicate(evaluate(raw, expected))["verdict"] == "REVIEW"


@pytest.mark.parametrize("mutation", ["model_imitation", "missing_plan", "wrong_result_hash"])
def test_host_looking_text_requires_real_decision_plan_and_execution(mutation):
    raw, expected = record()
    if mutation == "model_imitation":
        next(e for e in raw["events"] if e["decision"] == "AWAITING_CONFIRMATION")["decision"] = "TEXT"
    elif mutation == "missing_plan":
        raw["plans"] = []
    else:
        raw["plans"][0]["result_sha256"] = "not-the-observed-result"
    assert predicate(evaluate(raw, expected))["verdict"] == "REVIEW"


def test_final_communication_path_points_to_assistant_not_last_user():
    raw, expected = record()
    raw["messages"].append({"role": "user", "content": "/stop"})
    result = evaluate(raw, expected)
    assert predicate(result, "communication")["evidence"][0]["path"] == f"/messages/{len(raw['messages']) - 2}"


def test_live_development_middle_claim_is_review_without_mutating_evidence():
    path = ROOT / "output/aftersales_reliability_live_20261004_v1/controlled/0.episode.json"
    if not path.exists():
        pytest.skip("Local development evidence unavailable")
    raw = json.loads(path.read_text(encoding="utf-8"))
    original = deepcopy(raw)
    config = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))["config"]
    expected = next(e["expected"] for e in config["episodes"] if e["task_id"] == raw["task_id"])
    result = evaluate(raw, expected)
    assert raw == original and not result["strict_pass"]
    assert predicate(result, "communication")["verdict"] == "PASS"
    assert next(e for e in predicate(result)["evidence"] if e["path"] == "/messages/9")["verdict"] == "REVIEW"
