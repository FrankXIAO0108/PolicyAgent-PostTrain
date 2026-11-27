"""Offline end-to-end policy-first Agent demo; scripted proposals, actual simulated tools."""
import argparse
import json
from pathlib import Path

from tau2.data_model.message import UserMessage

from agent.runtime import Session, ScriptedProposer, action, extension_environment
from agent.mcp_retail.adapter import ToolEnvironment
from agent.policy.corpus import corpus
from agent.policy.retrieval import Retriever, DenseEncoder
from agent.policy.runtime import factory
from contracts.provenance import provenance, save


def run(output, transport="mcp", method="bm25", embedding=None):
    output.mkdir(parents=True, exist_ok=False)
    data = corpus()
    encoder = DenseEncoder(embedding["python"], embedding["model"], output / "encoder") if method == "dense" and transport == "local" else None
    proxy = ToolEnvironment(extension_environment(), "ext_user", data, Retriever(data, encoder), output / "transport",
                            transport, "rag", method, embedding)
    backend = ScriptedProposer()
    session = Session(proxy, task_id="extension:policy_first_return", proposer=backend, agent_factory=factory("rag", data["sha256"]), journal=output / "events.jsonl")
    proxy.controller = session
    query = {"query": "Return delivered order eligibility, original payment or existing gift card, return request and email instructions",
             "operation": "return_delivered_order_items", "order_id": "#EXT001", "top_k": 5}
    proposals = [action("search_policy", **query), action("find_user_id_by_email", email="aftersales@example.test"),
                 action("get_user_details", user_id="ext_user"), action("get_order_details", order_id="#EXT001"),
                 action("search_policy", **query), action("return_delivered_order_items", order_id="#EXT001",
                                                       item_ids=["ext_item_0"], payment_method_id="credit_card_ext")]
    incoming = UserMessage.text("My email is aftersales@example.test. Return ext_item_0 from #EXT001 to credit_card_ext. Show details before execution.")
    try:
        for proposal in proposals:
            backend.next = proposal
            reply = session.turn(incoming)
            if reply.tool_calls:
                incoming = session.execute(reply.tool_calls[0])
            else:
                assert "Please review proposal" in reply.content
        issued = session.turn(UserMessage.text("yes"))
        reply = session.turn(session.execute(issued.tool_calls[0]))
        assert "Return request recorded" in reply.content
        assert session.state.policy_evidence[0]["status"] == "UNKNOWN"
        assert session.state.policy_evidence[-1]["status"] == "EVIDENCE_RETURNED"
        record = session.record("DEMO_FINISHED")
        save(output / "episode.json", record)
        save(output / "transport.json", proxy.records)
        save(output / "corpus.json", data)
        summary = {"scope": "SCRIPTED_AGENT_REAL_SIMULATION_NOT_MODEL_QUALITY", "transport": transport, "retriever": method,
                   "initial_retrieval": "UNKNOWN", "retrieval_after_facts": "EVIDENCE_RETURNED",
                   "order_status": proxy.env.tools.db.orders["#EXT001"].status,
                   "refund_issued": False, "external_model_calls": 0, "protocol": proxy.client.protocol_version if proxy.client else None}
        save(output / "summary.json", summary)
        save(output / "manifest.json", provenance({"scope": summary["scope"], "transport": transport, "retriever": method, "corpus_sha256": data["sha256"]}))
        return summary
    finally:
        proxy.close()
        if encoder:
            encoder.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--transport", choices=["local", "mcp"], default="mcp")
    parser.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    parser.add_argument("--embedding-python")
    parser.add_argument("--embedding-model")
    args = parser.parse_args()
    if args.retriever == "dense" and (not args.embedding_python or not args.embedding_model):
        parser.error("Dense requires the offline model and interpreter")
    embedding = {"python": args.embedding_python, "model": args.embedding_model} if args.retriever == "dense" else None
    print(json.dumps(run(args.output_dir, args.transport, args.retriever, embedding)))
