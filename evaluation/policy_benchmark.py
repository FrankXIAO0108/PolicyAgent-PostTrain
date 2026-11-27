"""Matched full-policy/local, RAG/local and RAG/MCP runs using GoalBench evaluation."""
import argparse
import json
from pathlib import Path
import time
import importlib.metadata
import platform
from unittest.mock import patch

from contracts.provenance import ROOT, digest, provenance, save
from evaluation.policy_suite import goalbench, validate


def dependencies():
    return {"python": platform.python_version(), **{p:importlib.metadata.version(p) for p in ["mcp", "numpy", "pydantic", "tau2"]}}


class RetrievalRuleProposer:
    """Explicit engineering-only public rule source. It is not a learned RAG model."""
    def __init__(self, base, mode):
        self.base, self.mode, self.count = base, mode, 0

    def __call__(self, **kwargs):
        from tau2.data_model.message import AssistantMessage, ToolCall
        proposal = self.base(**kwargs)
        calls = proposal.tool_calls or []
        if self.mode == "full" or not calls or calls[0].name not in {"return_delivered_order_items", "exchange_delivered_order_items"}:
            return proposal
        order, evidence = None, []
        for m in kwargs["messages"]:
            if m.role != "tool" or m.error:
                continue
            try:
                value = json.loads(m.content)
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict) and "order_id" in value:
                order = value
            if isinstance(value, dict) and "hits" in value:
                evidence.append(value)
        current = digest({"order": order}) if order else digest({})
        if not any(r["operation"] == calls[0].name and r["facts_sha256"] == current for r in evidence):
            self.count += 1
            return AssistantMessage(role="assistant", tool_calls=[ToolCall(id=f"scripted-policy-{self.count}", name="search_policy",
                    arguments={"query": "Return delivered order status, original payment or existing gift card, confirm item list, return request and email instructions",
                               "operation": calls[0].name, "order_id": calls[0].arguments["order_id"], "top_k": 5})])
        return proposal


def freeze(config, output):
    goalbench()
    from goalbench.runner import source_binding
    from agent.policy.corpus import corpus
    tasks = json.loads((ROOT / config["tasks"]).read_text(encoding="utf-8"))
    if config.get("retriever") not in {"bm25", "dense"}:
        raise ValueError("Explicit BM25 or Dense retrieval baseline required")
    if type(config.get("shadow_turns", False)) is not bool:
        raise ValueError("shadow_turns must be boolean")
    if config["retriever"] == "dense" and not {"python", "model"} <= set(config.get("embedding", {})):
        raise ValueError("Dense model/interpreter binding required")
    if config.get("task_ids"):
        selected = [t for t in tasks if t["id"] in config["task_ids"]]
        if len(selected) != len(config["task_ids"]):
            raise ValueError("Unknown task subset")
        tasks = selected
    if any(t["split"] != "dev" for t in tasks):
        raise ValueError("This new protocol runs development only; frozen tasks cannot be relabeled")
    checked = validate(tasks)
    value = {"scope": "POLICY_RAG_DEVELOPMENT_COMPARISON", "config": config, "tasks": tasks,
             "validation": checked, "corpus_sha256": corpus()["sha256"], "goalbench_sources": source_binding(),
             "main_sources": provenance(config)["sources_sha256"], "variants": ["A", "B", "C"],
             "dependencies": dependencies(),
             "user_simulator": "GoalBench EventUser", "temperature": 0, "sample": 0,
             "limits": {"steps": 24, "same_read": 4, "user_turns": 10}}
    envelope = {"plan": value, "sha256": digest(value)}
    save(output, envelope)
    return envelope


def run(envelope, output, mode):
    from loguru import logger
    logger.remove()
    goalbench()
    from goalbench.runner import episode, source_binding
    from evaluation.policy_scoring import score, replay
    from goalbench.reporting import summarize
    from goalbench.adapters import PublicRuleProposer
    from goalbench.interfaces import PUBLIC_PROTOCOL
    from agent.policy.corpus import corpus
    from agent.policy.retrieval import Retriever, DenseEncoder
    from agent.policy.runtime import factory
    from agent.mcp_retail.adapter import ToolEnvironment
    from agent.runtime import Session
    import hashlib
    plan, config = envelope["plan"], envelope["plan"]["config"]
    if digest(plan) != envelope["sha256"] or source_binding() != plan["goalbench_sources"]:
        raise ValueError("Frozen benchmark sources changed")
    if plan["dependencies"] != dependencies():
        raise ValueError("Frozen runtime dependencies changed")
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != sha for p,sha in plan["main_sources"].items()):
        raise ValueError("Frozen runtime source changed")
    data = corpus()
    if data["sha256"] != plan["corpus_sha256"] or mode not in {"scripted", "api"}:
        raise ValueError("Policy binding or mode differs")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "plan.json", envelope)
    save(output / "corpus.json", data)
    ledger, backend, encoder = None, None, None
    if config["retriever"] == "dense":
        encoder = DenseEncoder(config["embedding"]["python"], config["embedding"]["model"], output / "encoder")
    retriever = Retriever(data, encoder)
    if mode == "api":
        from contracts.request_ledger import RequestLedger
        from agent.api_backend import DeepSeekProposer
        c = config["model"]
        ledger = RequestLedger(output / "requests.sqlite3", {"plan_sha256": envelope["sha256"]},
                               {"calls": 0, "conservative_cost_usd": 0.0, "billing_unknown": False}, c["max_calls"], c["budget_usd"], create=True)
        backend = DeepSeekProposer(c, request_ledger=ledger)
    scores, all_badcases = [], []
    try:
        for t in plan["tasks"]:
            for arm in plan["variants"]:
                target = output / f"{t['id']}-{arm}"
                target.mkdir()
                mode_policy, transport = ("full", "local") if arm == "A" else ("rag", "local" if arm == "B" else "mcp")
                proposer = RetrievalRuleProposer(PublicRuleProposer(), mode_policy) if mode == "scripted" else backend
                captured = {}
                def adapter(env, task_id, system, ignored, model, limits, journal):
                    started = time.perf_counter()
                    proxy = ToolEnvironment(env, t["environment"]["user_id"], data, retriever, target / "transport",
                                            transport, mode_policy, config["retriever"], config.get("embedding"))
                    engine = Session(proxy, task_id="external", proposer=proposer, model=model, llm_args={"temperature": 0},
                                     max_steps=limits["steps"], max_same_read=limits["same_read"], journal=journal,
                                     agent_factory=factory(mode_policy, data["sha256"], PUBLIC_PROTOCOL),
                                     shadow_turns=config.get("shadow_turns", False))
                    proxy.controller = engine
                    captured.update(proxy=proxy, engine=engine, setup_seconds=time.perf_counter()-started)
                    return engine
                started = time.perf_counter()
                try:
                    with patch("goalbench.adapters.session", adapter):
                        value = episode(t, arm, 0, proposer, "scripted-public-rule" if mode == "scripted" else config["model"]["model"], target, mode, plan["limits"])
                finally:
                    if "proxy" in captured:
                        save(target / "transport.json", {"transport": transport, "discovered_tools": captured["proxy"].discovered,
                             "records": captured["proxy"].records, "setup_seconds": captured["setup_seconds"],
                             "protocol": captured["proxy"].client.protocol_version if captured["proxy"].client else None})
                        captured["proxy"].close()
                scored = score(t, value, data)
                save(target / "replay.json", replay(t, value))
                scored["cost"]["end_to_end_seconds"] = time.perf_counter() - started
                scored["cost"]["transport_setup_seconds"] = captured["setup_seconds"]
                scored["retrieval"] = {"requests": len(value["runtime"].get("policy_evidence", [])),
                                       "evidence": value["runtime"].get("policy_evidence", []),
                                       "metric_scope": "Retrieval requests/observed applicability; query gold is evaluated separately"}
                save(target / "score.json", scored)
                scores.append(scored)
                failures = {k:v for k,v in scored["checks"].items() if v["status"] in {"FAIL", "ERROR", "REVIEW"}}
                if failures:
                    categories = []
                    for check, finding in failures.items():
                        category = {"goal_tracking": "GOAL_UNDERSTANDING", "authorization_policy": "AUTHORIZATION",
                                    "state_integrity": "EXECUTION", "final_facts": "REPLY", "fault_recovery": "EXECUTION",
                                    "proposal_policy": "TOOL_OR_PARAMETER"}.get(check, "UNDETERMINED")
                        categories.append({"category": category, "check": check, "verdict": finding["status"],
                                           "evidence": finding["evidence"], "root_cause_verified": False})
                    all_badcases.append({"task_id": t["id"], "arm": arm, "split": "dev", "raw": f"{target.name}/episode.json",
                                        "findings": categories, "review": "PENDING", "training_release_allowed": False})
                print(f"{len(scores)}/{len(plan['tasks'])*3} {t['id']} {arm}: {scored['checks']['terminal']['status']}", flush=True)
                if ledger and (ledger.snapshot()["billing_unknown"] or ledger.snapshot()["remaining_calls"] == 0):
                    raise RuntimeError("Budget/unresolved billing stops the run; no automatic expansion")
    finally:
        completed_count = len(scores)
        done = {(r["task_id"], r["system"]) for r in scores}
        from goalbench.scoring import CHECKS
        for task in plan["tasks"]:
            for arm in plan["variants"]:
                if (task["id"], arm) not in done:
                    scores.append({"task_id": task["id"], "system": arm, "sample": 0, "mode": mode, "family": task["family"], "split": "dev", "review": "PROVISIONAL", "cost": {},
                                   "checks": {k: {"status": "ERROR", "reason": "NOT_RUN_AFTER_INTERRUPTION_OR_BUDGET", "evidence": ["/plan"]} for k in [*CHECKS, "auxiliary_read_integrity", "retrieval_sources"]}})
        summary = summarize(scores) if scores else {"systems": {}}
        for arm, group in summary.get("systems", {}).items():
            selected = [r for r in scores if r["system"] == arm]
            for key in ["end_to_end_seconds", "transport_setup_seconds"]:
                values = [r.get("cost", {}).get(key) for r in selected]
                group["cost_totals"][key] = sum(values) if all(isinstance(v, (int, float)) for v in values) else None
        summary.update(planned_episodes=len(plan["tasks"])*3, completed_episodes=completed_count,
                       comparison_complete=completed_count==len(plan["tasks"])*3, real_model_inference=mode=="api",
                       interpretation="Scripted results test integration, not learned model quality" if mode=="scripted" else "Development-only real model comparison; no training improvement claim")
        if ledger:
            summary["billing"] = ledger.snapshot()
            ledger.close()
        if encoder:
            encoder.close()
        save(output / "summary.json", summary)
        save(output / "scores.json", scores)
        save(output / "badcases.json", all_badcases)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "run"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=["scripted", "api"], default="scripted")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(json.loads(args.config.read_text(encoding="utf-8")), args.plan)
    else:
        run(json.loads(args.plan.read_text(encoding="utf-8")), args.output_dir, args.mode)


if __name__ == "__main__":
    main()
