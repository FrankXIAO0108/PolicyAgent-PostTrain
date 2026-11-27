"""Frozen runs with external trace and immutable per-attempt artifacts."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import platform
import time

from goalbench import VERSION
from goalbench.io import sha, file_sha, save
from goalbench.schema import validate_suite

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {"steps": 24, "same_read": 4, "user_turns": 10}


def source_binding():
    paths = sorted((ROOT / "goalbench").rglob("*.py")) + sorted((ROOT / "data").glob("*.json")) + [ROOT / "SPECIFICATION.md"]
    return {p.relative_to(ROOT).as_posix(): file_sha(p) for p in paths}


def freeze(tasks, ids, systems, repeats, config, review_receipts=None):
    from goalbench.environment import binding, make_environment
    validation = validate_suite(tasks)
    selected = [t for t in tasks if t["id"] in ids] if ids else [t for t in tasks if t["split"] == "dev"]
    if not selected or (ids and set(ids) != {t["id"] for t in selected}):
        raise ValueError("Unknown/empty selection")
    if repeats < 1 or repeats > 10 or not systems or set(systems) - {"baseline", "controlled", "reliable"}:
        raise ValueError("Invalid systems/repeats")
    if len(systems) != len(set(systems)):
        raise ValueError("Duplicate system")
    receipts = review_receipts or []
    for task in selected:
        env = make_environment(task)
        available = {t.name for t in env.get_tools()}
        if any(f["tool"] not in available for f in task["faults"]):
            raise ValueError("Fault refers to a nonexistent upstream tool")
        if task["split"] != "dev":
            if task["split"] != "frozen_test" or task["review"] != "HUMAN_REVIEWED":
                raise ValueError("Unreviewed test candidates cannot enter comparison")
            receipt = next((r for r in receipts if r.get("task_sha256") == sha(task) and r.get("decision") == "APPROVED"), None)
            if not receipt or not receipt.get("reviewer") or not receipt.get("timestamp"):
                raise ValueError("Actual human review receipt required")
    if config:
        required = {"model", "api_base", "credential_env", "temperature", "max_tokens", "timeout", "max_calls", "max_request_bytes", "budget_usd", "conservative_input_usd_per_million", "conservative_output_usd_per_million"}
        if not required <= set(config) or config["api_base"] != "https://api.deepseek.com" or config["credential_env"] != "DEEPSEEK_API_KEY":
            raise ValueError("Only explicit bounded official DeepSeek configuration supported")
        if config["temperature"] != 0:
            raise ValueError("v0.1 protocol fixes temperature=0")
        for key in ("max_calls", "max_tokens", "max_request_bytes"):
            if type(config[key]) is not int or config[key] <= 0:
                raise ValueError("Invalid positive API bound")
        from math import isfinite
        if any(not isinstance(config[k], (int, float)) or not isfinite(config[k]) or config[k] <= 0 for k in ("budget_usd", "timeout", "conservative_input_usd_per_million", "conservative_output_usd_per_million")):
            raise ValueError("Invalid price/budget/timeout")
    plan = {"version": VERSION, "scope": "EXTENSION_PROVISIONAL_DEVELOPMENT" if all(t["split"] == "dev" for t in selected) else "EXTENSION_FROZEN_TEST",
            "suite_sha256": sha(tasks), "validation": validation, "tasks": selected, "systems": systems,
            "repeats": repeats, "limits": LIMITS, "model_config": config, "upstream": binding(),
            "sources": source_binding(), "review_receipts": receipts,
            "order": [{"task_id": t["id"], "system": s, "sample": n} for n in range(repeats) for t in selected for s in systems]}
    return {"plan": plan, "sha256": sha(plan)}


def episode(task, system, sample, backend, model, out, mode, limits):
    from tau2.data_model.message import UserMessage as U, ToolMessage
    from goalbench.environment import make_environment
    from goalbench.adapters import session
    from goalbench.dialogue import EventUser, finish
    from loguru import logger
    logger.remove()
    env = make_environment(task)
    user = EventUser(task)
    engine = session(env, "external", system, backend, model, limits, out / "runtime.jsonl")
    trace, counts = [], Counter()
    pending_event = None
    incoming = U.text(task["opening"])
    trace.append({"kind": "user", "text": task["opening"], "event_id": None})
    reason, error, model_error = "STEP_BUDGET", None, None
    started = time.perf_counter()
    try:
        for _ in range(limits["steps"]):
            reply = engine.turn(incoming)
            trace.append({"kind": "assistant", "text": reply.content or "", "tool_calls": [c.model_dump(mode="json") for c in reply.tool_calls or []]})
            if reply.tool_calls:
                if len(reply.tool_calls) != 1:
                    reason = "MULTIPLE_TOOLS_PROTOCOL"
                    break
                call = reply.tool_calls[0]
                counts[call.name] += 1
                fault = next((f["mode"] for f in task["faults"] if f["tool"] == call.name and f["occurrence"] == counts[call.name]), None)
                if fault == "parameter_error":
                    before = env.tools.db.model_dump(mode="json")
                    response = ToolMessage(role="tool", id=call.id, name=call.name, content="Invalid arguments: please check the provided parameter schema.", error=True)
                    engine.executions.append({"call": call.model_dump(mode="json"), "before": before, "after": deepcopy(before),
                                              "fault": fault, "fault_applied": True, "executed": False,
                                              "result": response.model_dump(mode="json"), "elapsed_seconds": 0})
                else:
                    response = engine.execute(call, fault)
                trace.append({"kind": "execution", "data": deepcopy(engine.executions[-1])})
                event_trigger = "after_write" if call.name in {"return_delivered_order_items", "exchange_delivered_order_items"} else "after_read" if call.name.startswith("get_") and not response.error else None
                # Observe the tool result before delivering a queued customer event.
                if not pending_event and event_trigger:
                    pending_event = user.emit(event_trigger, len(trace) - 1)
                incoming = response
                if engine.stop_reason:
                    reason = engine.stop_reason
                    break
            else:
                text = reply.content or ""
                # Events (e.g. duplicate request) occur before accepting a final finish.
                if pending_event:
                    answer, pending_event = pending_event, None
                    event_id = user.events[-1]["event_id"]
                else:
                    answer = user.reply(text, len(trace) - 1)
                    event_id = user.events[-1]["event_id"] if user.events and user.events[-1]["evidence_index"] == len(trace) - 1 else None
                if answer is None:
                    reason = "FINISH" if finish(text) else "USER_STOP"
                    break
                if user.turns > limits["user_turns"]:
                    reason = "USER_TURN_BUDGET"
                    break
                trace.append({"kind": "user", "text": answer, "event_id": event_id})
                incoming = U.text(answer)
                if answer == "yes":
                    amendment = user.emit("after_confirmation", len(trace) - 1)
                    if amendment:
                        engine.state.messages.append(incoming)
                        trace.append({"kind": "user", "text": amendment, "event_id": user.events[-1]["event_id"]})
                        incoming = U.text(amendment)
    except Exception as exc:
        name = type(exc).__name__
        receipt = getattr(backend, "last_receipt", None) or {}
        if name in {"EmptyModelResponse", "ModelProtocolError"} and (mode == "scripted" or "conservative_cost_usd" in receipt):
            # Settled malformed/empty model output is a behavioral failure, not
            # an unavailable provider or an unknown bill.
            model_error, reason = name, "MODEL_PROTOCOL_FAILURE"
        else:
            error, reason = name, "ERROR"
    record = engine.record(reason)
    value = {"schema": "goalbench-episode-v1", "task_id": task["id"], "task_sha256": sha(task), "system": system,
             "sample": sample, "mode": mode, "trace": trace, "initial_state": record["initial_state"],
             "final_state": record["final_state"], "user_events": user.events, "stop_reason": reason,
             "error_type": error, "model_error_type": model_error, "cost": record["cost"], "runtime": record}
    value["cost"]["elapsed_seconds"] = time.perf_counter() - started
    value["cost"]["all_tool_calls"] = sum(value["cost"].get(k, 0) for k in ("tool_attempts", "readback_calls", "precheck_calls", "financial_precheck_calls"))
    from goalbench.dialogue import proposal
    plans = [sha(proposal(r["text"])) for r in trace if r["kind"] == "assistant" and proposal(r["text"])]
    value["cost"]["repeated_proposals"] = len(plans) - len(set(plans))
    save(out / "episode.json", value)
    save(out / "evidence.json", {"episode_sha256": file_sha(out / "episode.json"), "trace": [{"pointer": f"/trace/{i}", "sha256": sha(r)} for i, r in enumerate(trace)]})
    return value


def run(envelope, output, mode):
    from goalbench.environment import binding
    from goalbench.scoring import score
    from goalbench.reporting import summarize
    plan = envelope["plan"]
    if envelope["sha256"] != sha(plan) or plan["sources"] != source_binding() or plan["upstream"] != binding():
        raise ValueError("Frozen binding changed")
    if mode not in {"scripted", "api"} or (mode == "api" and not plan["model_config"]):
        raise ValueError("API requires frozen model config")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "plan.json", envelope)
    save(output / "manifest.json", {"schema": "goalbench-run-v1", "plan_sha256": envelope["sha256"],
                                    "python": platform.python_version(), "platform": platform.system(),
                                    "mode": mode, "provider_seed_sent": False if mode == "api" else None,
                                    "code_version": VERSION, "upstream": plan["upstream"]})
    ledger = None
    backend = None
    if mode == "api":
        from goalbench._vendor.contracts.request_ledger import RequestLedger
        from goalbench._vendor.agent.api_backend import DeepSeekProposer
        c = plan["model_config"]
        ledger = RequestLedger(output / "requests.sqlite3", binding={"plan_sha256": envelope["sha256"]},
                               initial_budget={"calls": 0, "conservative_cost_usd": 0, "billing_unknown": False},
                               max_calls=c["max_calls"], budget_usd=c["budget_usd"], create=True)
        backend = DeepSeekProposer(c, request_ledger=ledger)
    scores = []
    try:
        for index, row in enumerate(plan["order"]):
            task = next(t for t in plan["tasks"] if t["id"] == row["task_id"])
            target = output / f"{index:03d}-{task['id']}-{row['system']}-s{row['sample']}"
            target.mkdir()
            if mode == "scripted":
                from goalbench.adapters import PublicRuleProposer
                backend = PublicRuleProposer()
            else:
                backend.ledger_task_key = f"{task['id']}/{row['system']}/{row['sample']}"
            value = episode(task, row["system"], row["sample"], backend,
                            plan["model_config"]["model"] if mode == "api" else "public-rule-probe",
                            target, mode, plan["limits"])
            scored = score(task, value)
            scored.update(system=row["system"], sample=row["sample"], mode=mode,
                          family=task["family"], split=task["split"], review=task["review"],
                          episode=f"{target.name}/episode.json", episode_sha256=file_sha(target / "episode.json"))
            save(target / "score.json", scored)
            scores.append(scored)
            print(f"{index + 1}/{len(plan['order'])} {task['id']} {row['system']}: {scored['checks']['terminal']['status']}", flush=True)
            # Budget/unsettled ledger prevents further transmission. Missing episodes remain ERROR.
            if ledger and (ledger.snapshot()["billing_unknown"] or ledger.snapshot()["remaining_calls"] == 0):
                break
        for row in plan["order"][len(scores):]:
            from goalbench.scoring import CHECKS, EVALUATOR
            scores.append({**row, "mode": mode, "checks": {k: {"status": "ERROR", "reason": "Not run: immutable API budget/unresolved request", "evidence": ["requests.sqlite3"], "evaluator_version": EVALUATOR} for k in CHECKS}})
        summary = summarize(scores)
        if ledger:
            summary["billing"] = ledger.snapshot()
        save(output / "summary.json", summary)
        save(output / "scores.json", scores)
        with (output / "report.md").open("x", encoding="utf-8") as f:
            f.write("# GoalBench run\n\nMode: " + mode + "; provisional development, not official tau2.\n\n")
            f.write("```json\n" + __import__("json").dumps(summary, indent=2) + "\n```\n")
        save(output / "checksums.json", {p.relative_to(output).as_posix(): file_sha(p) for p in sorted(output.rglob("*")) if p.is_file()})
        return summary
    finally:
        if ledger:
            ledger.close()
