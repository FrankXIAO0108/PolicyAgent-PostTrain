"""Offline return interaction using only the Agent and shared contracts."""
from tau2.data_model.message import UserMessage

from agent.aftersales import RETURN
from agent.runtime import Session, action, extension_environment
from contracts.provenance import provenance, save


def run(output):
    proposals = iter([
        action("find_user_id_by_email", email="aftersales@example.test"),
        action("get_user_details", user_id="ext_user"),
        action("get_order_details", order_id="#EXT001"),
        action(RETURN, order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext"),
    ])
    def propose(**kwargs):
        return next(proposals)
    manifest = provenance({"model": "offline-script", "temperature": 0.0, "seed": 300}, scope="agent")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "manifest.json", manifest)
    session = Session(extension_environment(), task_id="extension:agent_demo", proposer=propose,
                      model="offline-script", journal=output / "events.jsonl")
    response = session.turn(UserMessage.text(
        "My email is aftersales@example.test. Return ext_item_0 from #EXT001 to credit_card_ext."))
    while response.tool_calls:
        response = session.turn(session.execute(response.tool_calls[0]))
    confirmation = response.content
    approved = session.turn(UserMessage.text("yes"))
    receipt = session.turn(session.execute(approved.tool_calls[0]))
    save(output / "episode.json", session.record())
    summary = {"scope": "SCRIPTED_AGENT_DEMO_NOT_MODEL_EVALUATION", "external_model_calls": 0,
               "confirmation": confirmation, "receipt": receipt.content,
               "order_status": session.env.tools.db.orders["#EXT001"].status}
    save(output / "summary.json", summary)
    return summary
