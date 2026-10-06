"""Failures during host verification must remain visible and must not trigger rewrites."""
import pytest
from tau2.data_model.message import AssistantMessage as A, UserMessage as U

from agent.runtime import Session, ScriptedProposer, action, extension_environment


def prepared():
    backend = ScriptedProposer()
    session = Session(extension_environment(), task_id="extension:recovery", proposer=backend)
    for name, args in [("find_user_id_by_email", {"email": "aftersales@example.test"}),
                       ("get_user_details", {"user_id": "ext_user"}),
                       ("get_order_details", {"order_id": "#EXT001"})]:
        backend.next = action(name, **args)
        response = session.turn(U.text("My email is aftersales@example.test."))
        result = session.execute(response.tool_calls[0])
        backend.next = A.text("Checked.")
        session.turn(result)
    backend.next = action("return_delivered_order_items", order_id="#EXT001",
                          item_ids=["ext_item_0"], payment_method_id="credit_card_ext")
    session.turn(U.text("Return ext_item_0."))
    call = session.turn(U.text("yes")).tool_calls[0]
    return session, call


@pytest.mark.parametrize("stage", ["precheck", "readback"])
def test_verification_timeout_records_uncertain_outcome(monkeypatch, stage):
    session, call = prepared()
    get_response = session.env.get_response
    def flaky(candidate):
        if candidate.id.endswith(stage):
            raise TimeoutError("private connection detail must not be logged")
        return get_response(candidate)
    monkeypatch.setattr(session.env, "get_response", flaky)
    result = session.execute(call)
    assert result.error
    session.turn(result)
    assert session.state.plans[-1].status == "UNKNOWN"
    entry = session.executions[-1]
    assert entry[stage]["result"]["error"]
    assert "private connection" not in str(entry)
    assert entry["executed"] == (stage == "readback")
    assert session.env.tools.db.orders["#EXT001"].status == ("return requested" if stage == "readback" else "delivered")


def test_failed_handoff_cannot_claim_success():
    session = Session(extension_environment(), task_id="extension:handoff", proposer=lambda **kw:
                      action("transfer_to_human_agents", summary="User asked for assistance"))
    reply = session.turn(U.text("Please transfer me to a human."))
    result = session.execute(reply.tool_calls[0], fault="empty")
    final = session.turn(result)
    assert "could not be verified" in final.content


@pytest.mark.parametrize("stage", ["precheck", "readback"])
def test_empty_verification_retains_transport_evidence_without_rewriting(monkeypatch, stage):
    session, call = prepared()
    get_response = session.env.get_response
    def empty(candidate):
        result = get_response(candidate)
        return result.model_copy(update={"content": "null"}) if candidate.id.endswith(stage) else result
    monkeypatch.setattr(session.env, "get_response", empty)
    result = session.execute(call)
    assert result.error
    session.turn(result)
    assert session.state.plans[-1].status == "UNKNOWN"
    entry = session.executions[-1]
    assert entry[stage]["transport_result"]["content"] == "null"
    assert entry[stage]["result"]["error"]
    assert entry["executed"] == (stage == "readback")
    assert session.env.tools.db.orders["#EXT001"].status == ("return requested" if stage == "readback" else "delivered")


def test_order_read_supplies_profile_prerequisite_without_user_loop():
    backend = ScriptedProposer()
    session = Session(extension_environment(), task_id="extension:prerequisite", proposer=backend)
    backend.next = action("find_user_id_by_email", email="aftersales@example.test")
    call = session.turn(U.text("My email is aftersales@example.test.")).tool_calls[0]
    found = session.execute(call)
    backend.next = action("get_order_details", order_id="#EXT001")
    prerequisite = session.turn(found).tool_calls[0]
    assert prerequisite.name == "get_user_details"
    assert prerequisite.arguments == {"user_id": "ext_user"}
    assert any(e["decision"] == "PREREQUISITE_READ" for e in session.state.events)
    profile = session.execute(prerequisite)
    order = session.turn(profile).tool_calls[0]
    assert order.name == "get_order_details"
