"""Offline GoalBench Retail tool-access and controller-role interventions."""
from collections import Counter
from contextlib import redirect_stdout
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from contracts.provenance import ROOT, digest
from .tracker import read_json, save_json, sha256


RELEASE = ROOT / "benchmark_release"
DEFAULT_SUITE = RELEASE / "modular_data/tasks.v2.json"
# This adapter archives full DB snapshots. Only the released synthetic input
# is in scope; an arbitrary customer DB needs a separately reviewed projection.
SYNTHETIC_SUITE_DIGEST = "d6d18981a94f86ba139c326c4ec042661b6ca57c54c65826d2960fe02500baa7"
LIMITS = {"steps": 24, "tools": 64, "user_turns": 10, "same_read": 4}
TOOL_ACCESS = ("all", "without_product_details")
AGENT_ROLES = ("proposer_only", "proposer_with_controller")
PRODUCT_TOOL = "get_product_details"
RAW = "retail_episodes.jsonl.gz"
SUMMARY = "condition.json"


def retail_tasks(suite_path=DEFAULT_SUITE):
    return [t["id"] for t in read_json(suite_path) if t["domain"] == "retail" and t["split"] == "dev"]


def _worker_call(operation, suite_path, **kwargs):
    # GoalBench's standalone distribution imports its own top-level packages.
    # Keep these imports and upstream logging out of the caller's interpreter.
    request = {"operation": operation, "suite_path": str(Path(suite_path).resolve()), **kwargs}
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (ROOT, RELEASE))),
           "PYTHONIOENCODING": "utf-8", "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    done = subprocess.run([sys.executable, "-m", "research_infra.retail_ablation"], cwd=ROOT, env=env,
                          input=json.dumps(request), encoding="utf-8", stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=600)
    if done.returncode or not done.stdout.strip():
        raise RuntimeError("Local retail worker failed; use the pinned tau2 Python environment")
    reply = json.loads(done.stdout)
    if "error" in reply:
        raise ValueError(f"Local retail worker: {reply['error']}")
    return reply["result"]


def retail_binding(suite_path, task_ids):
    return _worker_call("binding", suite_path, task_ids=list(task_ids))


def run_condition(suite_path, task_ids, *, tool_access, agent_role, limits, seed, output):
    return _worker_call("run", suite_path, task_ids=list(task_ids), tool_access=tool_access, agent_role=agent_role,
                        limits=limits, seed=seed, output=str(Path(output).resolve()))


def verify_condition(suite_path, run_dir):
    return _worker_call("verify", suite_path, output=str(Path(run_dir).resolve()))


def _select(suite, task_ids):
    from goalbench_next.domains.retail import RetailDomain
    from goalbench_next.schema import validate

    data = read_json(suite)
    if digest(data) != SYNTHETIC_SUITE_DIGEST:
        raise ValueError("Full episode export requires the released synthetic GoalBench suite")
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("Expected distinct nonempty retail task IDs")
    tasks = [t for t in data if t["domain"] == "retail" and t["split"] == "dev"]
    by_id = {t["id"]: t for t in tasks}
    if len(tasks) != len(by_id) or not set(task_ids) <= by_id.keys():
        raise ValueError("Only uniquely identified Retail development fixtures may run")
    selected = [by_id[key] for key in task_ids]
    for task in selected:
        validate(task, RetailDomain())
    return selected


def _binding(suite, tasks):
    from goalbench.environment import binding
    from goalbench_next.kernel import sources

    native = binding()  # Checks the live pinned tau2 checkout, including tracked modifications.
    return {"suite_sha256": sha256(suite), "task_sha256": {t["id"]: digest(t) for t in tasks},
            "upstream_commit": native["commit"], "policy_sha256": native["policy_sha256"],
            "upstream_sources_sha256": digest(native["sources"]), "upstream_source_files": native["sources"],
            "release_sources_sha256": {"benchmark_release/" + k: v for k, v in sources().items()}}


def _registry(access, role):
    from goalbench_next.adapters.retail import RetailControllerAdapter, RetailRuleAdapter
    from goalbench_next.contracts import Decision
    from goalbench_next.domains.retail import RetailDomain
    from goalbench_next.registry import Registry

    if access not in TOOL_ACCESS or role not in AGENT_ROLES:
        raise ValueError("Unknown retail intervention")

    class Domain(RetailDomain):
        def public_interface(self, environment):
            policy, tools = super().public_interface(environment)
            if access == "without_product_details":
                tools = [t for t in tools if t["function"]["name"] != PRODUCT_TOOL]
            return policy, tools

        def create(self, task):
            environment = super().create(task)
            invoke = environment.invoke
            allowed = {t["function"]["name"] for t in self.public_interface(environment)[1]}

            def dispatch(action):
                if action.name not in allowed:
                    raise RuntimeError("Unadvertised action escaped the tool gate")
                return invoke(action)

            environment.invoke = dispatch
            return environment

    class Agent:
        def __init__(self):
            # Both released adapters instantiate the same public rule proposer.
            cls = RetailRuleAdapter if role == "proposer_only" else RetailControllerAdapter
            self.delegate = cls()

        def step(self, observation):
            offered = sorted(t["function"]["name"] for t in observation.tools)
            reply = self.delegate.step(observation)
            proposed = [vars(a).copy() for a in reply.actions]
            denied = [a for a in proposed if a["name"] not in offered]
            reply.audit["tool_gate"] = {"offered": offered, "proposed": proposed, "denied_actions": denied}
            if denied:
                # Keep the unexecuted proposal in audit; emit no tool call to the kernel.
                return Decision(text="A required tool is unavailable.", finish={"outcome": "tool_unavailable"},
                                audit=reply.audit)
            return reply

    registry = Registry()
    registry.add_domain(Domain())
    registry.add_adapter("retail-ablation", Agent, "retail-ablation-v1", supports=["retail"], mode="SCRIPTED_ENGINEERING")
    return registry


def _describe(task, raw, scored, offered, role):
    # Include observable actions and receipts in the fingerprint. Native agent
    # call IDs can contain randomly generated session UUIDs; compare the
    # normalized execution link instead of dropping the association.
    steps, calls, effects = [], {}, Counter()
    for row in raw["trace"]:
        kind = row["kind"]
        if kind == "user":
            steps.append(["user", row["text"], row["event_id"]])
        elif kind == "assistant":
            decision = row["data"]
            gate = decision["audit"]["tool_gate"]
            if gate["offered"] != offered:
                raise ValueError("Public tool set changed during an episode")
            proposed = gate["proposed"]
            blocked = [a for a in proposed if a["name"] not in offered]
            if (gate["denied_actions"] != blocked or decision["actions"] != ([] if blocked else proposed)):
                raise ValueError("Recorded actions disagree with the pre-dispatch decision")
            denied = [(a["name"], a["arguments"]) for a in gate["denied_actions"]]
            if denied and (decision["actions"] or any(name in offered for name, _ in denied)):
                raise ValueError("Invalid unavailable-tool decision")
            actions = []
            for a in decision["actions"]:
                if a["id"] in calls or a["name"] not in offered:
                    raise ValueError("Duplicate action ID or unadvertised tool call")
                calls[a["id"]] = len(calls), a["name"], a["arguments"]
                actions.append([a["name"], a["arguments"]])
            effects["unavailable_tool_requests"] += len(denied)
            events = decision["audit"].get("controller_events", [])
            effects["controller_events"] += len(events)
            steps.append(["agent", decision["text"], actions, decision["proposal"], decision["finish"], denied])
        elif kind == "execution":
            a = row["call"]
            if a["id"] not in calls or calls[a["id"]][1:] != (a["name"], a["arguments"]):
                raise ValueError("Execution is not bound to an offered agent action")
            effects["executed_tool_calls"] += int(row["executed"])
            effects["db_mutations"] += row["before"] != row["after"]
            steps.append(["execution", calls[a["id"]][0], a["name"], a["arguments"], digest(row["before"]),
                          digest(row["after"]), row["result"], row["underlying_result"], row["executed"],
                          row["fault"], row["fault_applied"]])
        else:
            raise ValueError("Unknown retail trace event")
    if raw["error_type"] or raw["mode"] != "SCRIPTED_ENGINEERING" or (
            raw["task_id"] != task["id"] or raw["task_sha256"] != digest(task)):
        raise ValueError("Incomplete or non-scripted retail episode")
    checks = {name: v["status"] for name, v in scored["checks"].items()}
    if "ERROR" in checks.values():
        raise ValueError("Retail evaluator error")
    if role == "proposer_only" and effects["controller_events"]:
        raise ValueError("Controller events in proposer-only condition")
    semantics = [task["id"], raw["task_sha256"], digest(raw["initial_state"]), digest(raw["final_state"]),
                 steps, raw["stop_reason"], checks]
    return {"task_id": task["id"], "semantic_sha256": digest(semantics), "checks": checks,
            "stop_reason": raw["stop_reason"], "initial_state_sha256": digest(raw["initial_state"]),
            "final_state_sha256": digest(raw["final_state"]), "decision_calls": raw["cost"]["decision_calls"],
            "proposer_calls": raw["cost"]["backend_proposals"], "elapsed_seconds": raw["cost"]["elapsed_seconds"],
            **{name: effects[name] for name in ("executed_tool_calls", "db_mutations", "unavailable_tool_requests", "controller_events")}}


def _summary(rows):
    by_check = {c: dict(Counter(row["checks"][c] for row in rows)) for c in rows[0]["checks"]}
    terminal = by_check["retail.terminal"]
    passed, failed = terminal.get("PASS", 0), terminal.get("FAIL", 0)
    metrics = {k: sum(row[k] for row in rows) for k in ("decision_calls", "proposer_calls", "executed_tool_calls",
                                                          "db_mutations", "unavailable_tool_requests", "controller_events")}
    metrics.update(task_count=len(rows), terminal_pass_tasks=passed, terminal_decided_tasks=passed + failed,
                   terminal_review_tasks=terminal.get("REVIEW", 0), terminal_fail_tasks=failed,
                   terminal_pass_rate=passed / (passed + failed) if passed + failed else None,
                   authorization_policy_fail_tasks=by_check["retail.authorization_policy"].get("FAIL", 0),
                   state_integrity_fail_tasks=by_check["retail.state_integrity"].get("FAIL", 0),
                   final_facts_review_tasks=by_check["retail.final_facts"].get("REVIEW", 0),
                   mean_latency_seconds=math.fsum(r["elapsed_seconds"] for r in rows) / len(rows),
                   input_tokens=None, output_tokens=None, api_cost_usd=0.0)
    return {"metrics": metrics, "semantic_sha256": digest([r["semantic_sha256"] for r in rows]),
            "checks_by_status": by_check, "tasks": rows}


def _run(suite, tasks, access, role, limits, seed, output, *, verify):
    from goalbench_next.kernel import execute, score
    from goalbench_next.verification import replay

    if (type(seed) is not int or seed < 0 or set(limits) != set(LIMITS)
            or any(type(v) is not int or not 1 <= v <= 200 for v in limits.values())):
        raise ValueError("Invalid experiment seed or fixed bounds")
    registry = _registry(access, role)
    binding = _binding(suite, tasks)
    domain = registry.domain("retail")
    policy, schemas = domain.public_interface(domain.create(tasks[0]))
    offered = sorted(s["function"]["name"] for s in schemas)
    des = {"schema_version": "retail-intervention-v1", "suite_sha256": sha256(suite), "task_ids": [t["id"] for t in tasks],
           "tool_access": access, "agent_role": role, "limits": limits, "seed": seed, "offered_tools": offered,
           "public_tool_schemas_sha256": digest(schemas), "public_policy_sha256": digest(policy),
           "upstream_commit": binding["upstream_commit"], "upstream_sources_sha256": binding["upstream_sources_sha256"],
           "retail_policy_sha256": binding["policy_sha256"], "release_sources_digest": digest(binding["release_sources_sha256"])}
    rows = []
    if verify:
        stored = read_json(output / SUMMARY)
        if stored["raw_sha256"] != sha256(output / RAW):
            raise ValueError("Raw Retail episode checksum mismatch")
        with gzip.open(output / RAW, "rt", encoding="utf-8") as stream:
            for task, line in zip(tasks, stream, strict=True):
                item = json.loads(line)
                raw = item["episode"]
                replay(task, raw, registry)
                scored = score(task, raw, registry)
                if item["score"] != scored:
                    raise ValueError("External Retail score mismatch")
                rows.append(_describe(task, raw, scored, offered, role))
    else:
        output.mkdir(parents=True, exist_ok=True)
        with (output / RAW).open("xb") as file, gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as stream:
            for task in tasks:
                raw = execute(task, "retail-ablation", seed, registry, limits)
                scored = score(task, raw, registry)
                item = json.dumps({"episode": raw, "score": scored}, ensure_ascii=False, allow_nan=False,
                                  separators=(",", ":")) + "\n"
                stream.write(item.encode("utf-8"))
                stream.flush()
                rows.append(_describe(task, raw, scored, offered, role))
    summary = des | _summary(rows) | {"raw_file": RAW, "raw_sha256": sha256(output / RAW)}
    if verify:
        if summary != stored:
            raise ValueError("Condition summary or semantic evidence differs from replay")
        return {"metrics": summary["metrics"], "semantic_sha256": summary["semantic_sha256"]}
    save_json(output / SUMMARY, summary)
    return {"metrics": summary["metrics"], "artifacts": [SUMMARY, RAW], "cost_usd": 0.0}


def _process(request):
    suite = Path(request["suite_path"])
    if request["operation"] == "binding":
        return _binding(suite, _select(suite, request["task_ids"]))
    output = Path(request["output"])
    verify = request["operation"] == "verify"
    if not verify and request["operation"] != "run":
        raise ValueError("Unknown worker operation")
    condition = read_json(output / SUMMARY) if verify else request
    return _run(suite, _select(suite, condition["task_ids"]), condition["tool_access"], condition["agent_role"],
                condition["limits"], condition["seed"], output, verify=verify)


if __name__ == "__main__":
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        try:
            result = {"result": _process(request)}
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result, allow_nan=False))
