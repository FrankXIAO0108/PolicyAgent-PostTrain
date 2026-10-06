"""Adversarial execution probes; scripted proposals are not model evaluations."""
import json

import pytest
from tau2.data_model.message import AssistantMessage as A, UserMessage as U

from agent.local_backend import EmptyModelResponse, ModelProtocolError
from agent.reliability import cheapest_evidence, check_goal
from agent.runtime import Session, ScriptedProposer, action, extension_environment
from agent.write_contract import WriteRejected


def session(outputs=None, price=25.0):
    backend = ScriptedProposer() if outputs is None else lambda **kw: next(outputs)
    env = extension_environment("pending")
    env.tools.db.products["ext_product"].variants["ext_item_1"].price = price
    return Session(env, task_id="extension:reliability",
                   proposer=backend, reliability_harness=True), backend


def prepare(price=30.0):
    s, b = session(price=price)
    for name, args in [("find_user_id_by_email", {"email": "aftersales@example.test"}),
                       ("get_user_details", {"user_id": "ext_user"}),
                       ("get_order_details", {"order_id": "#EXT001"}),
                       ("get_product_details", {"product_id": "ext_product"})]:
        b.next = action(name, **args)
        call = s.turn(U.text("My email is aftersales@example.test.")).tool_calls[0]
        result = s.execute(call)
        b.next = A.text("Facts received.")
        s.turn(result)
    return s, b


def modification():
    return action("modify_pending_order_items", order_id="#EXT001", item_ids=["ext_item_0"],
                  new_item_ids=["ext_item_1"], payment_method_id="credit_card_ext")


def test_empty_turn_continues_once_without_fabricated_user():
    s, _ = session(iter([A.text(""), A.text("Please provide your order.")]))
    reply = s.turn(U.text("Help with my order."))
    assert reply.content == "Please provide your order."
    assert len(s.model_calls) == 2 and s.empty_repairs == 1
    assert [m.role for m in s.state.messages] == ["user", "assistant"]
    assert s.model_calls[0]["parsed_action"] == "EMPTY"
    assert s.record("TEST_END")["completion"]["turn_end_is_task_success"] is False


def test_empty_turn_budget_is_session_wide_and_checkpointed(tmp_path):
    s, _ = session(iter([A.text(""), A.text("Please clarify.")]))
    s.turn(U.text("Help."))
    path = tmp_path / "session.json"
    s.checkpoint(path, "test-config")
    restored = Session.restore(path, "test-config", proposer=lambda **kw: A.text(""))
    with pytest.raises(EmptyModelResponse):
        restored.turn(U.text("Continue."))
    assert restored.stop_reason == "EMPTY_MODEL_TURN_LIMIT"
    assert len(restored.model_calls) == 3


@pytest.mark.parametrize("exception", [TimeoutError, ModelProtocolError])
def test_transport_and_truncation_not_retried(exception):
    calls = []
    def backend(**kw):
        calls.append(1)
        raise exception("failure")
    s, _ = session()
    s.backend = backend
    with pytest.raises(exception):
        s.turn(U.text("Help."))
    assert len(calls) == 1 and s.empty_repairs == 0


def test_invalid_expression_feedback_and_changed_proposal_recovery():
    s, b = session()
    b.next = action("calculate", expression="min(153.23, 135.24)")
    first = s.execute(s.turn(U.text("Compare these prices.")).tool_calls[0])
    assert "identifiers are unsupported" in first.content
    b.next = action("calculate", expression="min(153.23,135.24)")
    second = s.execute(s.turn(first).tool_calls[0])
    assert s.executions[-1]["duplicate_failure_blocked"]
    assert not s.executions[-1]["executed"]
    b.next = action("calculate", expression="153.23 - 135.24")
    third = s.execute(s.turn(second).tool_calls[0])
    assert not third.error
    assert float(third.content) == pytest.approx(17.99)


def test_price_claim_replaced_with_scoped_facts_without_write():
    s, b = prepare()
    b.next = A.text("The 30 dollar item is the cheapest, no cheaper option exists.")
    reply = s.turn(U.text("Which is cheapest?"))
    assert '"minimum_price": "25.00"' in reply.content
    event = s.state.events[-1]
    assert event["decision"] == "PRICE_CLAIM_REPLACED"
    assert "30 dollar" in event["raw_model_proposal"]["content"]
    assert not s.state.plans


def test_bound_goal_blocks_more_expensive_write_and_changed_intent():
    s, b = prepare()
    s.turn(U.text('/goal {"product_id":"ext_product","options":{}}'))
    b.next = modification()
    reply = s.turn(U.text("yes"))
    assert "violates the bound cheapest goal" in reply.content
    assert not s.state.plans
    s.turn(U.text("Actually I want size M."))
    assert s.state.cheapest_goal["status"] == "SUSPENDED"
    s.turn(U.text('/goal {"product_id":"ext_product","options":{"size":"M"}}'))
    quote = s.turn(U.text("yes"))
    assert "Please review proposal" in quote.content
    assert s.state.plans[-1].status == "WAITING_CONFIRMATION"
    assert not any(r["call"]["name"] == "modify_pending_order_items" for r in s.executions)


@pytest.mark.parametrize("difference,effect", [(5, "charge"), (-5, "refund"), (0, "no_change")])
def test_signed_quote_confirm_write_and_receipt(difference, effect):
    s, b = prepare(25 + difference)
    b.next = modification()
    quote = s.turn(U.text("Switch to size M."))
    assert f'"payment_effect":"{effect}"' in quote.content
    call = s.turn(U.text("yes")).tool_calls[0]
    result = s.execute(call)
    reply = s.turn(result)
    assert f"Payment effect: {effect}" in reply.content
    assert s.state.plans[-1].status == "SUCCEEDED"
    assert s.env.tools.db.orders["#EXT001"].payment_history[-1].amount == abs(difference)
    assert len(s.executions[-1]["financial_prechecks"]) == 2


def test_changed_price_after_confirmation_prevents_write():
    s, b = prepare()
    b.next = modification()
    s.turn(U.text("Switch to M."))
    call = s.turn(U.text("yes")).tool_calls[0]
    s.env.tools.db.products["ext_product"].variants["ext_item_1"].price = 90
    result = s.execute(call)
    assert result.error and not s.executions[-1]["executed"]
    assert s.env.tools.db.orders["#EXT001"].status == "pending"
    receipt = s.turn(result)
    assert "was not executed" in receipt.content
    assert s.state.plans[-1].status == "SUPERSEDED"
    assert not s.state.locked_orders


def test_ties_filters_unavailable_and_missing_prices():
    product = {"product_id": "p", "variants": {
        "a": {"available": True, "price": 10, "options": {"size": "M"}},
        "b": {"available": True, "price": 10, "options": {"size": "M"}},
        "c": {"available": False, "price": 1, "options": {"size": "M"}},
        "d": {"available": True, "price": 5, "options": {"size": "S"}}}}
    assert cheapest_evidence(product, {"size": "M"})["item_ids"] == ["a", "b"]
    assert cheapest_evidence(product)["item_ids"] == ["d"]
    with pytest.raises(WriteRejected):
        cheapest_evidence(product, {"size": "XXL"})
    product["variants"]["a"]["price"] = None
    with pytest.raises(WriteRejected):
        cheapest_evidence(product)


def test_goal_cannot_match_unrelated_order_item():
    with pytest.raises(WriteRejected):
        check_goal({"product_id": "p", "options": {}, "status": "ACTIVE"},
                   {"order_id": "o", "item_ids": ["x"], "new_item_ids": ["y"]},
                   {"o": {"items": [{"item_id": "x", "product_id": "other"}]}},
                   {"p": {"product_id": "p", "variants": {"y": {"price": 1, "available": True}}}})


def test_invalid_goal_supersedes_confirmation():
    s, b = prepare()
    b.next = modification()
    s.turn(U.text("Modify."))
    s.turn(U.text('/goal {"product_id":"p","options":[],"extra":true}'))
    assert s.state.pending_plan is None
    assert s.state.plans[-1].status == "SUPERSEDED"
    assert json.loads(s.state.plans[-1].preview_json)["quote"]["payment_effect"] == "charge"


def test_failed_expression_memory_survives_pause(tmp_path):
    s, b = session()
    b.next = action("calculate", expression="min(1,2)")
    result = s.execute(s.turn(U.text("Compare.")).tool_calls[0])
    b.next = A.text("Please clarify your next request.")
    s.turn(result)
    path = tmp_path / "pause.json"
    s.checkpoint(path, "cfg")
    restored = Session.restore(path, "cfg", proposer=lambda **kw: action("calculate", expression=" min(1, 2) "))
    restored.execute(restored.turn(U.text("Try again.")).tool_calls[0])
    assert restored.executions[-1]["duplicate_failure_blocked"]
    assert not restored.executions[-1]["executed"]


def test_uncertain_write_is_not_mistaken_for_known_prevention():
    s, b = prepare()
    b.next = modification()
    s.turn(U.text("Switch to M."))
    call = s.turn(U.text("yes")).tool_calls[0]
    result = s.execute(call, fault="timeout_after")
    receipt = s.turn(result)
    assert s.state.plans[-1].status == "UNKNOWN"
    assert not s.state.plans[-1].execution_prevented
    assert "could not be verified" in receipt.content
    assert "#EXT001" in s.state.locked_orders


def test_cheapest_clarification_is_not_replaced():
    s, b = session()
    b.next = A.text("Do you want the cheapest available variant?")
    reply = s.turn(U.text("Help me pick one."))
    assert reply.content == b.next.content
    assert s.state.events[-1]["decision"] == "TEXT"


def test_empty_checkpoint_protocol_output_recovers_without_fake_dialogue():
    from agent.protocol_adapter import CheckpointProtocolAdapter, PROTOCOL
    outputs = iter([A.text(""), action("respond_to_user", message="Please provide your order.")])
    s, _ = session()
    s.backend = CheckpointProtocolAdapter(lambda **kw: next(outputs), interaction_protocol=PROTOCOL)
    assert s.turn(U.text("Help.")).content == "Please provide your order."
    assert s.model_calls[0]["error_type"] == "EmptyModelResponse"
    assert len(s.model_calls) == 2
    assert not s.executions
