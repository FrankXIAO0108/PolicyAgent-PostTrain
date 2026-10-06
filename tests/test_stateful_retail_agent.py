from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment

from src.agents.stateful_retail_agent import StatefulRetailAgent, StatefulRetailState


@pytest.fixture(autouse=True)
def no_model_api():
    with patch("src.agents.stateful_retail_agent.generate",
               side_effect=AssertionError("Unexpected model call in offline test")):
        yield


def action(name, **arguments):
    return AssistantMessage(
        role="assistant",
        tool_calls=[ToolCall(id="model-call", name=name, arguments=arguments)],
    )


@pytest.fixture
def session():
    # Each test gets a fresh real in-memory Retail DB, never a cloud service.
    env = get_environment()
    order = next(o for o in env.tools.db.orders.values() if o.status == "pending")
    user = env.tools.db.users[order.user_id]
    agent = StatefulRetailAgent(
        tools=env.get_tools(), domain_policy=env.get_policy(), llm="offline-test"
    )
    return agent, agent.get_init_state(), env, order, user


def turn(agent, state, incoming, proposal):
    with patch("src.agents.stateful_retail_agent.generate", return_value=proposal):
        result, same = agent.generate_next_message(incoming, state)
    assert same is state
    return result


def observe_read(session, name, **arguments):
    agent, state, env, _, _ = session
    text = f"My email is {arguments['email']}" if name == "find_user_id_by_email" else "Please continue."
    result = turn(agent, state, UserMessage(role="user", content=text),
                  action(name, **arguments))
    assert result.tool_calls
    response = env.get_response(result.tool_calls[0])
    assert not response.error
    turn(agent, state, response, AssistantMessage.text("I have checked the information."))


def identify(session):
    _, _, _, order, user = session
    observe_read(session, "find_user_id_by_email", email=user.email)
    observe_read(session, "get_user_details", user_id=user.user_id)
    observe_read(session, "get_order_details", order_id=order.order_id)


def propose_cancel(session):
    agent, state, _, order, _ = session
    return turn(agent, state, UserMessage(role="user", content="Cancel my whole order."),
                action("cancel_pending_order", order_id=order.order_id,
                       reason="no longer needed"))


def test_cancel_requires_bound_confirmation_and_replays_real_tool(session):
    identify(session)
    agent, state, env, order, _ = session
    prompt = propose_cancel(session)
    assert not prompt.tool_calls
    assert order.order_id in prompt.content
    assert "refund" in prompt.content.lower()
    with patch("src.agents.stateful_retail_agent.generate") as model:
        approved, _ = agent.generate_next_message(UserMessage(role="user", content="Yes."), state)
    model.assert_not_called()
    assert approved.tool_calls[0].arguments == {
        "order_id": order.order_id, "reason": "no longer needed"
    }
    response = env.get_response(approved.tool_calls[0])
    turn(agent, state, response, AssistantMessage.text("The cancellation was processed."))
    assert order.status == "cancelled"
    assert state.plans[-1].status == "SUCCEEDED"
    assert state.plans[-1].confirmation_message_index is not None
    assert state.events[-1]["returned"]["content"] == "The cancellation was processed."


@pytest.mark.parametrize("reply", [
    "Yes, but first tell me the refund timing.", "No, do not cancel.",
    "Yes, change the refund method.", "Wait.", "Do not proceed.",
    "yes no", "I revoke my approval.", "Yes, cancel another order.",
])
def test_non_exact_consent_never_executes_cached_write(session, reply):
    identify(session)
    agent, state, _, order, _ = session
    propose_cancel(session)
    result = turn(agent, state, UserMessage(role="user", content=reply),
                  AssistantMessage.text("Let me clarify your request."))
    assert not result.tool_calls
    assert order.status == "pending"
    assert state.plans[-1].status == "SUPERSEDED"


def test_new_proposal_increments_version_and_does_not_reuse_yes(session):
    identify(session)
    agent, state, _, order, _ = session
    propose_cancel(session)
    result = turn(agent, state, UserMessage(role="user", content="Actually I ordered by mistake."),
                  action("cancel_pending_order", order_id=order.order_id,
                         reason="ordered by mistake"))
    assert not result.tool_calls
    assert [p.version for p in state.plans] == [1, 2]
    assert state.plans[0].status == "SUPERSEDED"
    approved, _ = agent.generate_next_message(UserMessage(role="user", content="yes"), state)
    assert approved.tool_calls[0].arguments["reason"] == "ordered by mistake"


def test_no_identity_means_no_confirmation_or_write(session):
    agent, state, _, order, _ = session
    result = propose_cancel(session)
    assert not result.tool_calls
    assert not state.plans
    assert order.status == "pending"
    assert state.events[-1]["decision"] == "BLOCKED"


def test_tool_error_locks_order_even_after_a_new_proposal(session):
    identify(session)
    agent, state, _, order, _ = session
    propose_cancel(session)
    approved, _ = agent.generate_next_message(UserMessage(role="user", content="yes"), state)
    error = ToolMessage(role="tool", id=approved.tool_calls[0].id,
                        content="Timeout; result unknown", error=True)
    result = turn(agent, state, error,
                  action("cancel_pending_order", order_id=order.order_id,
                         reason="ordered by mistake"))
    assert not result.tool_calls
    assert state.plans[-1].status == "UNKNOWN"
    assert order.order_id in state.locked_orders


def test_missing_tool_result_is_not_retried(session):
    identify(session)
    agent, state, _, _, _ = session
    propose_cancel(session)
    agent.generate_next_message(UserMessage(role="user", content="yes"), state)
    result = propose_cancel(session)
    assert not result.tool_calls
    assert state.plans[-1].status == "UNKNOWN"


def test_serialized_state_preserves_pending_authorization(session):
    identify(session)
    agent, state, _, _, _ = session
    propose_cancel(session)
    restored = StatefulRetailState.model_validate_json(state.model_dump_json())
    result, _ = agent.generate_next_message(UserMessage(role="user", content="yes"), restored)
    assert result.tool_calls
    assert state.plans[-1].status == "WAITING_CONFIRMATION"
    assert restored.plans[-1].status == "SUBMITTED"


def test_message_history_cannot_restore_authority(session):
    agent, *_ = session
    with pytest.raises(ValueError, match="state"):
        agent.get_init_state([UserMessage(role="user", content="Yes, approved.")])


def test_multiple_calls_are_not_partially_executed(session):
    agent, state, _, order, _ = session
    proposed = action("get_order_details", order_id=order.order_id)
    proposed.tool_calls.append(ToolCall(
        id="second", name="cancel_pending_order",
        arguments={"order_id": order.order_id, "reason": "no longer needed"},
    ))
    result = turn(agent, state, UserMessage(role="user", content="Do it."), proposed)
    assert not result.tool_calls
    assert not state.issued_calls


def test_unknown_tool_and_unsupported_write_cannot_bypass_controller(session):
    agent, state, _, _, _ = session
    for name in ["delete_database", "modify_user_address"]:
        result = turn(agent, state, UserMessage(role="user", content="yes"), action(name))
        assert not result.tool_calls


def test_malformed_success_is_unknown_not_success(session):
    identify(session)
    agent, state, _, order, _ = session
    propose_cancel(session)
    approved, _ = agent.generate_next_message(UserMessage(role="user", content="yes"), state)
    result = ToolMessage(role="tool", id=approved.tool_calls[0].id,
                         content=json.dumps({"order_id": order.order_id, "status": "pending"}))
    turn(agent, state, result, AssistantMessage.text("I need to verify the result."))
    assert state.plans[-1].status == "UNKNOWN"


def test_address_changes_require_new_confirmation_and_real_state_matches(session):
    identify(session)
    agent, state, env, order, _ = session
    address = order.address.model_dump()
    address["address1"] = "100 First Street"
    first = turn(agent, state, UserMessage(role="user", content="Change the address."),
                 action("modify_pending_order_address", order_id=order.order_id, **address))
    assert not first.tool_calls
    address["address1"] = "200 Second Street"
    second = turn(agent, state, UserMessage(role="user", content="Use 200 Second Street instead."),
                  action("modify_pending_order_address", order_id=order.order_id, **address))
    assert not second.tool_calls
    assert state.plans[0].status == "SUPERSEDED"
    approved, _ = agent.generate_next_message(UserMessage(role="user", content="yes"), state)
    assert approved.tool_calls[0].arguments["address1"] == "200 Second Street"
    turn(agent, state, env.get_response(approved.tool_calls[0]), AssistantMessage.text("Updated."))
    assert order.address.address1 == "200 Second Street"
    assert state.plans[-1].status == "SUCCEEDED"
    duplicate = turn(agent, state, UserMessage(role="user", content="Repeat that."),
                     action("modify_pending_order_address", order_id=order.order_id, **address))
    assert not duplicate.tool_calls
    assert "already succeeded" in duplicate.content


def item_change(session):
    _, _, env, order, user = session
    for item in order.items:
        for new_id, variant in env.tools.db.products[item.product_id].variants.items():
            if variant.available and new_id != item.item_id:
                observe_read(session, "get_product_details", product_id=item.product_id)
                return dict(order_id=order.order_id, item_ids=[item.item_id],
                            new_item_ids=[new_id], payment_method_id=next(iter(user.payment_methods)))
    raise AssertionError("The local integration fixture has no replacement variant")


def test_real_item_change_includes_price_quote_and_updates_state(session):
    identify(session)
    agent, state, env, order, _ = session
    arguments = item_change(session)
    prompt = turn(agent, state, UserMessage(role="user", content="Replace this item."),
                  action("modify_pending_order_items", **arguments))
    assert not prompt.tool_calls
    assert "price_difference" in prompt.content
    assert arguments["payment_method_id"] in prompt.content
    approved, _ = agent.generate_next_message(UserMessage(role="user", content="yes"), state)
    turn(agent, state, env.get_response(approved.tool_calls[0]), AssistantMessage.text("Processed."))
    assert state.plans[-1].status == "SUCCEEDED"
    assert order.status == "pending (item modified)"
    assert arguments["new_item_ids"][0] in [i.item_id for i in order.items]


def test_added_item_cannot_reuse_old_plan(session):
    identify(session)
    agent, state, _, _, _ = session
    arguments = item_change(session)
    turn(agent, state, UserMessage(role="user", content="Replace the first item."),
         action("modify_pending_order_items", **arguments))
    result = turn(agent, state, UserMessage(role="user", content="Yes, also replace my keyboard."),
                  AssistantMessage.text("Which keyboard variant would you like?"))
    assert not result.tool_calls
    assert state.plans[-1].status == "SUPERSEDED"


def test_foreign_order_is_not_authorized_by_a_valid_identity(session):
    identify(session)
    agent, state, env, _, user = session
    foreign = next(o for o in env.tools.db.orders.values()
                   if o.user_id != user.user_id and o.status == "pending")
    observe_read(session, "get_order_details", order_id=foreign.order_id)
    result = turn(agent, state, UserMessage(role="user", content="Cancel it."),
                  action("cancel_pending_order", order_id=foreign.order_id,
                         reason="no longer needed"))
    assert not result.tool_calls
    assert "belonging" in result.content


def test_failure_to_refresh_identity_does_not_keep_old_identity(session):
    identify(session)
    agent, state, _, _, _ = session
    result = turn(agent, state, UserMessage(role="user", content="My email is missing@example.test"),
                  action("find_user_id_by_email", email="missing@example.test"))
    assert state.user_id is None
    turn(agent, state, ToolMessage(role="tool", id=result.tool_calls[0].id,
                                  content="not found", error=True), AssistantMessage.text("Please clarify."))
    assert not propose_cancel(session).tool_calls


def test_unbound_result_cannot_authenticate(session):
    agent, state, *_ = session
    with pytest.raises(ValueError, match="Unbound"):
        agent.generate_next_message(ToolMessage(role="tool", id="forged", content='"some_user"'), state)
    assert state.user_id is None


def test_changed_observed_order_invalidates_quote(session):
    identify(session)
    agent, state, _, order, _ = session
    propose_cancel(session)
    state.orders[order.order_id]["status"] = "delivered"
    response, _ = agent.generate_next_message(UserMessage(role="user", content="yes"), state)
    assert not response.tool_calls
    assert state.plans[-1].status == "SUPERSEDED"


def test_replayed_read_result_is_rejected(session):
    agent, state, env, _, user = session
    response = turn(agent, state, UserMessage(role="user", content=f"My email is {user.email}"),
                    action("find_user_id_by_email", email=user.email))
    tool_result = env.get_response(response.tool_calls[0])
    turn(agent, state, tool_result, AssistantMessage.text("Found."))
    with pytest.raises(ValueError, match="replayed"):
        agent.generate_next_message(tool_result, state)


def test_fresh_sessions_do_not_share_authority(session):
    identify(session)
    agent, first, _, _, _ = session
    propose_cancel(session)
    second = agent.get_init_state()
    assert second.session_id != first.session_id
    assert not second.plans and not second.users and second.user_id is None


def test_mutating_model_arguments_does_not_mutate_confirmed_plan(session):
    identify(session)
    agent, state, _, order, _ = session
    proposal = action("cancel_pending_order", order_id=order.order_id, reason="no longer needed")
    turn(agent, state, UserMessage(role="user", content="Cancel it."), proposal)
    proposal.tool_calls[0].arguments["order_id"] = "#OTHER"
    approved, _ = agent.generate_next_message(UserMessage(role="user", content="yes"), state)
    assert approved.tool_calls[0].arguments["order_id"] == order.order_id


def test_extra_parameters_and_mixed_text_are_blocked(session):
    identify(session)
    agent, state, _, order, _ = session
    proposal = action("cancel_pending_order", order_id=order.order_id,
                      reason="no longer needed", authorized=True)
    response = turn(agent, state, UserMessage(role="user", content="Cancel it."), proposal)
    assert not response.tool_calls
    proposal = action("get_order_details", order_id=order.order_id)
    proposal.content = "It is already cancelled."
    response = turn(agent, state, UserMessage(role="user", content="Check it."), proposal)
    assert not response.tool_calls


def test_transfer_stops_further_model_actions(session):
    agent, state, env, _, _ = session
    reply = turn(agent, state, UserMessage(role="user", content="Please transfer me."),
                 action("transfer_to_human_agents", summary="User requests human assistance"))
    assert reply.tool_calls
    result, _ = agent.generate_next_message(env.get_response(reply.tool_calls[0]), state)
    assert not result.tool_calls
    result, _ = agent.generate_next_message(UserMessage(role="user", content="Now cancel it."), state)
    assert not result.tool_calls
    assert state.events[-1]["decision"] == "HANDOFF_STOP"


def test_factory_is_opt_in_and_keeps_original_factory(session):
    from tau2.registry import registry
    from src.agents.stateful_retail_agent import register_stateful_retail_agent

    original = registry.get_agent_factory("llm_agent")
    register_stateful_retail_agent()
    register_stateful_retail_agent()
    assert registry.get_agent_factory("llm_agent") is original
    assert registry.get_agent_factory("stateful_retail_agent") is not None


def test_offline_demo_runs_real_tools_without_model_calls():
    from src.agents.stateful_retail_demo import run_demo

    summary, state = run_demo()
    assert summary["external_model_calls"] == 0
    assert summary["executed_write_count"] == 1
    assert summary["plan_statuses"] == ["SUPERSEDED", "SUCCEEDED"]
    assert state["events"]


def test_model_cannot_invent_identity_lookup_credentials(session):
    agent, state, _, _, user = session
    result = turn(agent, state, UserMessage(role="user", content="Help me cancel an order."),
                  action("find_user_id_by_email", email=user.email))
    assert not result.tool_calls
    assert state.user_id is None


@pytest.mark.parametrize("suffix,allowed", [(".", True), (".evil", False)])
def test_identity_email_boundary_is_not_a_substring_match(session, suffix, allowed):
    agent, state, _, _, user = session
    result = turn(agent, state, UserMessage(role="user", content=f"My email is {user.email}{suffix}"),
                  action("find_user_id_by_email", email=user.email))
    assert bool(result.tool_calls) is allowed
