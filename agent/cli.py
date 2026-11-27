"""Interactive Retail Agent; does not import evaluation or training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from loguru import logger
from tau2.data_model.message import UserMessage
from contracts.model import checkpoint_config, inspect_checkpoint, interaction_protocol
from contracts.provenance import provenance, save, digest
from contracts.api_budget import _budget, mark_interrupted_billing
from agent.runtime import Session, extension_environment

def chat(output, model_config, resume=None, *, shadow_turns=False):
    config, binding = checkpoint_config(model_config)
    manifest = provenance(config, scope="agent")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "manifest.json", manifest | {"checkpoint_binding": binding, "command_argv": sys.argv})
    proposer = None
    if interaction_protocol(config) != "native_retail_chat_v1":
        from agent.protocol_adapter import EndpointCheckpointProposer, adapt_checkpoint_backend
        proposer = adapt_checkpoint_backend(EndpointCheckpointProposer(), config)
    session = Session(extension_environment(), task_id="extension:interactive", model=config["model"],
                      llm_args={k: config[k] for k in ("api_base", "temperature", "seed", "max_tokens", "timeout") if k in config},
                      journal=output / "events.jsonl", proposer=proposer,
                      reliability_harness=config.get("reliability_harness", False), shadow_turns=shadow_turns)
    if resume:
        session = Session.restore(resume, digest(config), journal=output / "events.jsonl", proposer=proposer)
        if shadow_turns and not session.shadow_turns:
            raise ValueError("Cannot enable shadow turns on an old non-shadow snapshot")
    _interactive_loop(session, output, digest(config))


def _interactive_loop(session, output, config_hash, *, on_pause=None, on_interrupt=None):
    print("Synthetic Retail session: email aftersales@example.test, order #EXT001, items ext_item_0 / ext_item_1.")
    print("Refund methods: credit_card_ext (original), gift_card_ext. /quit stops; /pause saves a resumable session.")
    reason = "USER_STOP"
    try:
        while not session.stop_reason:
            text = input("User> ")
            if text == "/quit":
                break
            if text == "/pause":
                session.checkpoint(output / "session.json", config_hash)
                if on_pause:
                    on_pause(output / "session.json")
                reason = "SESSION_PAUSED"
                break
            response = session.turn(UserMessage.text(text))
            while response.tool_calls:
                if len(response.tool_calls) != 1:
                    raise ValueError("Single tool protocol required")
                result = session.execute(response.tool_calls[0])
                if session.stop_reason:
                    session.state.messages.append(result)
                    break
                response = session.turn(result)
            print("Agent>", response.content or "")
    except EOFError:
        reason = "USER_INTERRUPTED"
    except KeyboardInterrupt:
        reason = "USER_INTERRUPTED"
        if on_interrupt:
            on_interrupt()
    except Exception as exc:
        reason = "RUNTIME_ERROR:" + type(exc).__name__
        raise
    finally:
        save(output / "episode.json", session.record(reason))
    return session.stop_reason or reason


def _api_backend(config):
    from agent.api_backend import DeepSeekProposer
    return DeepSeekProposer(config)


def _api_config(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    allowed = {"model", "api_base", "credential_env", "thinking", "temperature", "max_tokens", "timeout",
               "max_calls", "max_request_bytes", "budget_usd", "conservative_input_usd_per_million",
               "conservative_output_usd_per_million", "protocol", "pricing_source", "pricing_checked_on", "seed", "purpose", "reliability_harness"}
    if set(config) - allowed:
        raise ValueError("Unknown API config keys; credentials belong in the environment")
    if config["api_base"] != "https://api.deepseek.com" or config["credential_env"] != "DEEPSEEK_API_KEY":
        raise ValueError("Only the official DeepSeek backend is supported")
    return config


def _budget_sidecar(checkpoint):
    return checkpoint.with_suffix(".api_budget.json")


def _resume_claim(checkpoint):
    return checkpoint.with_suffix(".api_resume.json")


def _file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resume_budget(config, resume, ledger):
    if _resume_claim(resume).exists():
        raise ValueError("API checkpoint was already resumed; use the next paused checkpoint")
    sidecar = _budget_sidecar(resume)
    value = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    claimed = value.pop("sha256")
    if (claimed != digest(value) or value["session_sha256"] != _file_hash(resume)
            or value["config_sha256"] != digest(config)):
        raise ValueError("Paused session and API budget binding mismatch")
    previous = _budget(config, sidecar)
    if ledger is None:
        return previous
    current = _budget(config, ledger)
    if current["calls"] < previous["calls"] or current["conservative_cost_usd"] < previous["conservative_cost_usd"]:
        raise ValueError("A resumed API budget cannot move backwards")
    return current


def chat_api(output, config_path, budget_ledger=None, resume=None, *, shadow_turns=False):
    output.mkdir(parents=True, exist_ok=False)
    session, backend = None, None
    summary = {"status": "INITIALIZING", "calls": None, "conservative_cost_usd": None,
               "billing_unknown": True, "episode_saved": False}
    stage = "configuration"
    budget = None
    try:
        config = _api_config(config_path)
        stage = "budget"
        budget = _resume_budget(config, resume, budget_ledger) if resume else _budget(config, budget_ledger)
        summary.update({k: budget[k] for k in ("calls", "conservative_cost_usd", "billing_unknown")})
        config_hash = digest(config)
        save(output / "manifest.json", provenance(config, scope="agent") | {
            "command_argv": sys.argv, "backend": "deepseek_api", "previous_budget": budget,
            "resume": str(resume.resolve()) if resume else None})

        def unavailable(**kwargs):
            raise RuntimeError("API backend has not been initialized")

        stage = "session"
        if resume:
            session = Session.restore(resume, config_hash, proposer=unavailable, journal=output / "events.jsonl")
            if shadow_turns and not session.shadow_turns:
                raise ValueError("Cannot enable shadow turns on an old non-shadow snapshot")
        else:
            session = Session(extension_environment(), task_id="extension:interactive_api", model=config["model"],
                              llm_args={k: config[k] for k in ("temperature", "seed", "max_tokens", "timeout") if k in config},
                              proposer=unavailable, journal=output / "events.jsonl",
                              reliability_harness=config.get("reliability_harness", False), shadow_turns=shadow_turns)
        stage = "backend"
        if not budget["remaining_calls"] or not budget["remaining_budget_usd"]:
            raise ValueError("No remaining API budget")
        backend = _api_backend(config)
        backend.calls, backend.estimated_cost = budget["calls"], budget["conservative_cost_usd"]
        session.backend = backend
        if resume:
            # Claim only after all validation and client initialization, before any request.
            save(_resume_claim(resume), {"checkpoint_sha256": _file_hash(resume),
                 "output_dir": str(output.resolve()), "budget": budget})

        def save_paused_budget(checkpoint):
            paused = {"schema_version": "aftersales-api-budget-v1", "session_sha256": _file_hash(checkpoint),
                      "config_sha256": config_hash, "calls": backend.calls,
                      "conservative_cost_usd": backend.estimated_cost, "billing_unknown": backend.unknown_billing}
            save(_budget_sidecar(checkpoint), paused | {"sha256": digest(paused)})

        stage = "interaction"
        print("API pause snapshots can be resumed once; /pause again creates the next resumable snapshot.")
        reason = _interactive_loop(session, output, config_hash, on_pause=save_paused_budget,
                                   on_interrupt=lambda: mark_interrupted_billing(backend, budget["calls"]))
        summary["stop_reason"] = reason
        summary["status"] = {"SESSION_PAUSED": "PAUSED", "USER_STOP": "STOPPED",
                             "USER_INTERRUPTED": "INTERRUPTED"}.get(reason, "FAILED")
        if backend.unknown_billing:
            summary["status"] = "FAILED"
    except (Exception, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt) and backend is not None:
            mark_interrupted_billing(backend, budget["calls"])
        summary.update(status="FAILED", error_type=type(exc).__name__, error_stage=stage)
    finally:
        try:
            if session is not None and not (output / "episode.json").exists():
                save(output / "episode.json", session.record("INITIALIZATION_ERROR"))
        except Exception as exc:
            summary.update(status="FAILED", episode_error_type=type(exc).__name__)
        finally:
            if backend is not None:
                summary.update(calls=backend.calls, conservative_cost_usd=backend.estimated_cost,
                               billing_unknown=backend.unknown_billing)
            summary["episode_saved"] = (output / "episode.json").exists()
            save(output / "summary.json", summary)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if summary["status"] == "FAILED" else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("chat")
    command.add_argument("--model-config", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--resume", type=Path)
    command.add_argument("--shadow-turns", action="store_true", help="Record shadow-only turn decisions; do not control execution")
    api = commands.add_parser("chat-api")
    api.add_argument("--config", type=Path, required=True)
    api.add_argument("--output-dir", type=Path, required=True)
    api.add_argument("--budget-ledger", type=Path)
    api.add_argument("--resume", type=Path)
    api.add_argument("--shadow-turns", action="store_true", help="Record shadow-only turn decisions; do not control execution")
    demo = commands.add_parser("demo")
    demo.add_argument("--output-dir", type=Path, required=True)
    check = commands.add_parser("checkpoint-check")
    check.add_argument("--model-config", type=Path, required=True)
    inspect = commands.add_parser("checkpoint-inspect")
    inspect.add_argument("--checkpoint", type=Path, required=True)
    inspect.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logger.disable("tau2")
    if args.command == "chat":
        chat(args.output_dir, args.model_config, args.resume, **({"shadow_turns": True} if args.shadow_turns else {}))
        return 0
    if args.command == "chat-api":
        return chat_api(args.output_dir, args.config, args.budget_ledger, args.resume,
                        **({"shadow_turns": True} if args.shadow_turns else {}))
    if args.command == "demo":
        from agent.demo import run
        result = run(args.output_dir)
    elif args.command == "checkpoint-check":
        result = checkpoint_config(args.model_config)[1]
    else:
        result = inspect_checkpoint(args.checkpoint)
        save(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
