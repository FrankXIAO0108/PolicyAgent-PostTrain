"""Interactive policy Agent using local or real stdio MCP simulated Retail tools."""
import argparse
import json
from pathlib import Path

from tau2.data_model.message import UserMessage

from agent.api_backend import DeepSeekProposer
from agent.runtime import Session, extension_environment
from agent.mcp_retail.adapter import ToolEnvironment
from agent.policy.corpus import corpus
from agent.policy.retrieval import Retriever, DenseEncoder
from agent.policy.runtime import factory
from contracts.provenance import provenance, save
from contracts.request_ledger import RequestLedger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--backend", choices=["deepseek", "checkpoint"], default="deepseek")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--transport", choices=["local", "mcp"], default="mcp")
    parser.add_argument("--policy", choices=["full", "rag"], default="rag")
    parser.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    parser.add_argument("--embedding-python")
    parser.add_argument("--embedding-model")
    parser.add_argument("--shadow-turns", action="store_true", help="Record shadow flow without changing the driver")
    args = parser.parse_args()
    if args.retriever == "dense" and (not args.embedding_python or not args.embedding_model):
        parser.error("Dense requires an explicit local encoder interpreter and model path")
    config = json.loads(args.model_config.read_text(encoding="utf-8-sig"))
    if args.backend == "checkpoint":
        from contracts.model import checkpoint_config
        config, checkpoint_binding = checkpoint_config(args.model_config)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    data = corpus()
    binding = {"config": config, "transport": args.transport, "policy_mode": args.policy, "retriever": args.retriever,
               "corpus_sha256": data["sha256"]}
    if args.shadow_turns:
        binding["shadow_turns"] = True
    save(args.output_dir / "manifest.json", provenance(binding) | ({"checkpoint_binding": checkpoint_binding} if args.backend == "checkpoint" else {}))
    ledger = None
    if args.backend == "deepseek":
        ledger = RequestLedger(args.output_dir / "requests.sqlite3", binding,
                               {"calls": 0, "conservative_cost_usd": 0.0, "billing_unknown": False},
                               config["max_calls"], config["budget_usd"], create=True)
    encoder, proxy, session = None, None, None
    reason = "USER_STOP"
    try:
        if args.retriever == "dense" and args.transport == "local":
            encoder = DenseEncoder(args.embedding_python, args.embedding_model, args.output_dir / "encoder")
        embedding = {"python": args.embedding_python, "model": args.embedding_model} if args.retriever == "dense" else None
        proxy = ToolEnvironment(extension_environment(), "ext_user", data, Retriever(data, encoder), args.output_dir / "transport",
                                args.transport, args.policy, args.retriever, embedding)
        if args.backend == "checkpoint":
            from agent.protocol_adapter import adapt_checkpoint_backend, EndpointCheckpointProposer
            proposer = adapt_checkpoint_backend(EndpointCheckpointProposer(), config)
        else:
            proposer = DeepSeekProposer(config, request_ledger=ledger)
        session = Session(proxy, task_id="extension:interactive_policy", proposer=proposer,
                          model=config["model"], llm_args={k:config[k] for k in ["temperature", "seed", "api_base", "max_tokens", "timeout"] if k in config},
                          journal=args.output_dir / "events.jsonl", agent_factory=factory(args.policy, data["sha256"]),
                          shadow_turns=args.shadow_turns)
        proxy.controller = session
        print("Simulated Retail: aftersales@example.test, #EXT001, ext_item_0 / ext_item_1. /quit saves and exits.")
        print("This entry makes bounded model API calls. No real merchant/payment connection. Pause/restore is not enabled for this new transport.")
        while not session.stop_reason:
            text = input("User> ")
            if text == "/quit":
                break
            reply = session.turn(UserMessage.text(text))
            while reply.tool_calls and not session.stop_reason:
                result = session.execute(reply.tool_calls[0])
                if session.stop_reason:
                    session.state.messages.append(result)
                    break
                reply = session.turn(result)
            print("Agent>", reply.content or "")
    except (EOFError, KeyboardInterrupt):
        reason = "USER_INTERRUPTED"
    except Exception as exc:
        reason = "RUNTIME_ERROR:" + type(exc).__name__
        raise
    finally:
        if session:
            save(args.output_dir / "episode.json", session.record(reason))
        if proxy:
            save(args.output_dir / "transport.json", proxy.records)
            proxy.close()
        if encoder:
            encoder.close()
        if ledger:
            save(args.output_dir / "billing.json", ledger.snapshot())
            ledger.close()


if __name__ == "__main__":
    main()
