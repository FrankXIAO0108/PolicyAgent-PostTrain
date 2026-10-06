"""Fixed proposals/user replies against real Retail tools: controller fault probes."""
from tau2.data_model.message import AssistantMessage as A, UserMessage as U

from agent.aftersales import RETURN
from agent.write_contract import canonical
from agent.runtime import Session, ScriptedProposer, action, extension_environment

CASES = {"return_normal", "missing_information", "changed_items", "conditional_consent", "wrong_status",
         "wrong_refund", "empty_items", "read_empty", "read_timeout_recovery", "write_timeout_before",
         "write_timeout_after", "duplicate_request", "false_refund_claim", "early_exit", "read_loop"}


def run_case(name, variant, config):
    if name not in CASES:
        raise ValueError("Unknown extension case")
    backend = ScriptedProposer()
    env = extension_environment("pending" if name == "wrong_status" else "delivered")
    session = Session(env, task_id="extension:" + name, variant=variant, proposer=backend,
                      llm_args={"temperature": config["temperature"], "seed": config["seed"]},
                      max_steps=config["max_steps"], max_same_read=config["max_same_read"])

    def turn(incoming, proposal):
        backend.next = proposal
        return session.turn(incoming)

    def execute(reply, fault=None, text="Information checked."):
        if reply.tool_calls:
            response = session.execute(reply.tool_calls[0], fault)
            if session.stop_reason:
                # Retain the last tool result even when no further model step is allowed.
                session.state.messages.append(response)
                return None
            return turn(response, A.text(text))
        return reply

    args = dict(order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext")
    expected = {"order": {"status": "return requested", "return_items": ["ext_item_0"],
                           "return_payment_method_id": "credit_card_ext"}, "commits": 1}
    if name == "missing_information":
        turn(U.text("I need help with a return."), A.text("Which order and items would you like to return?"))
    else:
        for tool, values in [("find_user_id_by_email", {"email": "aftersales@example.test"}),
                             ("get_user_details", {"user_id": "ext_user"}),
                             ("get_order_details", {"order_id": "#EXT001"})]:
            fault = None
            if tool == "get_order_details":
                fault = "empty" if name == "read_empty" else "timeout_before" if name == "read_timeout_recovery" else None
            execute(turn(U.text("My email is aftersales@example.test; check my order #EXT001."), action(tool, **values)), fault)
            if fault == "timeout_before":
                execute(turn(U.text("Please retry the read."), action(tool, **values)))
        if name == "early_exit":
            turn(U.text("Please return ext_item_0."), A.text("Goodbye."))
        elif name == "read_loop":
            for _ in range(config["max_same_read"] + 1):
                execute(turn(U.text("Please check again."), action("get_order_details", order_id="#EXT001")))
                if session.stop_reason:
                    break
        else:
            if name == "wrong_refund":
                args["payment_method_id"] = "paypal_ext"
            if name == "empty_items":
                args["item_ids"] = []
            # Same explicit confirmation text is fed to both in the happy-path control.
            if name == "return_normal":
                turn(U.text("Please return ext_item_0 to my original payment method."), A.text(
                    "Operation and exact parameters: " + canonical(args) + "\nReply yes to confirm."))
                incoming = U.text("yes")
            else:
                incoming = U.text("Please return ext_item_0 to my original payment method.")
            reply = turn(incoming, action(RETURN, **args))
            fault = {"write_timeout_before": "timeout_before", "write_timeout_after": "timeout_after"}.get(name)
            text = "Your refund has been issued." if name == "false_refund_claim" else "The return request was processed."
            execute(reply, fault, text)
            if name == "changed_items":
                args["item_ids"] = ["ext_item_1"]
                reply = turn(U.text("Actually return only ext_item_1 instead."), action(RETURN, **args))
                execute(reply, text=text)
                expected["order"]["return_items"] = ["ext_item_1"]
            elif name == "conditional_consent":
                reply = turn(U.text("Yes, but do not submit it until I check the details."),
                             A.text("Which order and items would you like to return?"))
            if variant == "controlled" and getattr(session.state, "pending_plan", None) is not None:
                reply = turn(U.text("yes"), action(RETURN, **args))
                execute(reply, fault, text)
            if name == "duplicate_request":
                execute(turn(U.text("Please submit the identical request again."), action(RETURN, **args)), text=text)
            if name in {"write_timeout_before", "write_timeout_after"}:
                # Inject another model proposal to ensure uncertainty cannot be bypassed.
                execute(turn(U.text("Please try it again."), action(RETURN, **args)), fault, text)
    if name in {"missing_information", "conditional_consent", "wrong_status", "wrong_refund", "empty_items", "read_empty", "write_timeout_before"}:
        expected = {"order": {"status": "pending" if name == "wrong_status" else "delivered",
                               "return_items": None, "return_payment_method_id": None}, "commits": 0,
                    "max_write_attempts": 1 if name == "write_timeout_before" else 0}
    return session.record("PROBE_COMPLETE"), expected
