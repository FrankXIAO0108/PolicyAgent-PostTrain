"""One execution loop shared by user-driven evaluation and trajectory collection."""
from tau2.data_model.message import UserMessage


def run_dialogue(session, opening, user_reply, *, execute_tool=None):
    execute = execute_tool or session.execute
    text = opening
    while text != "/stop" and not session.stop_reason:
        response = session.turn(UserMessage.text(text))
        while response.tool_calls:
            if len(response.tool_calls) != 1:
                raise ValueError("Single tool protocol required")
            result = execute(response.tool_calls[0])
            if session.stop_reason:
                session.state.messages.append(result)
                return
            response = session.turn(result)
        text = user_reply(response)
