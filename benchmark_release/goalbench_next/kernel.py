"""Generic execution/event/evidence kernel. No business tool names or state fields."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import platform
import time

from goalbench.io import canonical, sha, file_sha, save
from goalbench_next import VERSION
from goalbench_next.contracts import Observation, decision, AgentFailure, check, STATUSES
from goalbench_next.events import ScenarioUser
from goalbench_next.schema import validate_suite

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {"steps": 24, "tools": 64, "user_turns": 10, "same_read": 4}
CORE_VERSION = "goalbench-core-v2"


def sources():
    # Dependency hashes are data, not eager runtime imports.
    paths = sorted((ROOT / "goalbench_next").rglob("*.py")) + sorted((ROOT / "goalbench").rglob("*.py"))
    paths += [ROOT / "MODULAR_SPECIFICATION.md"]
    return {p.relative_to(ROOT).as_posix(): file_sha(p) for p in paths}


def freeze(tasks, agents, repeats, registry, ids=None, receipts=None, limits=None):
    validation = validate_suite(tasks, registry)
    selected = [t for t in tasks if t["id"] in ids] if ids else [t for t in tasks if t["split"] == "dev"]
    if not selected or (ids and set(ids) != {t["id"] for t in selected}):
        raise ValueError("Unknown/empty task selection")
    if type(repeats) is not int or not 1 <= repeats <= 10 or not agents or len(agents) != len(set(agents)):
        raise ValueError("Invalid sampling or agents")
    bounds = limits or LIMITS
    if set(bounds) != set(LIMITS) or any(type(v) is not int or not 1 <= v <= 200 for v in bounds.values()):
        raise ValueError("Invalid finite run limits")
    for task in selected:
        if task["split"] != "dev":
            receipt = next((r for r in receipts or [] if r.get("task_sha256") == sha(task) and r.get("decision") == "APPROVED" and r.get("reviewer") and r.get("timestamp")), None)
            if task["split"] != "frozen_test" or task["review"] != "HUMAN_REVIEWED" or receipt is None:
                raise ValueError("Reviewed frozen test receipt required")
    runs = []
    for sample in range(repeats):
        for task in selected:
            for name in agents:
                spec = registry.adapters.get(name)
                if spec is None:
                    raise ValueError("Unregistered agent")
                if spec["supports"] and task["domain"] not in spec["supports"]:
                    continue
                runs.append({"task_id": task["id"], "agent": name, "sample": sample})
    if {r["task_id"] for r in runs} != {t["id"] for t in selected} or {r["agent"] for r in runs} != set(agents):
        raise ValueError("Every selected task/agent requires a compatible pair")
    plan = {"schema": "goalbench-plan-v2", "version": VERSION, "scope": "PROVISIONAL_DEVELOPMENT" if all(t["split"] == "dev" for t in selected) else "REVIEWED_FROZEN_TEST",
            "suite_sha256": sha(tasks), "validation": validation, "tasks": selected, "agents": agents,
            "repeats": repeats, "limits": bounds, "runs": runs, "sources": sources(),
            "plugins": registry.binding({t["domain"] for t in selected}, agents), "receipts": receipts or []}
    return {"plan": plan, "sha256": sha(plan)}


def execute(task, agent_name, sample, registry, bounds, output=None):
    domain = registry.domain(task["domain"])
    environment = domain.create(task)
    policy, tools = domain.public_interface(environment)
    canonical({"policy": policy, "tools": tools})
    agent = registry.agent(agent_name, task["domain"])
    customer = ScenarioUser(task, domain)
    trace, public, raw_calls, offered = [], [], [], []
    counts, repeated = Counter(), Counter()
    start = time.perf_counter()
    initial = deepcopy(environment.snapshot())
    stop, error, model_error = "STEP_BUDGET", None, None
    steps = tool_calls = user_turns = 0

    def append(row):
        trace.append(deepcopy(row))
        if output:
            with (Path(output) / "journal.jsonl").open("a", encoding="utf-8") as f:
                f.write(canonical({"index": len(trace) - 1, "row": row}) + "\n")

    def user(message):
        # Private event IDs/goal patches are audit metadata, never observations.
        append({"kind": "user", **message})
        public.append({"role": "user", "content": message["text"]})

    user({"text": task["opening"], "event_id": None})
    try:
        for _ in range(bounds["steps"]):
            steps += 1
            observation = Observation(policy, deepcopy(tools), deepcopy(public))
            response = decision(agent.step(observation))
            canonical(response.dump())
            original = response.dump()
            for index, action in enumerate(response.actions):
                action.id = action.id or f"call-{steps}-{index}"
            append({"kind": "assistant", "data": response.dump(), "raw_adapter_decision": original})
            raw_calls.extend(deepcopy(response.audit.get("model_calls", [])))
            public.append({"role": "assistant", "content": response.text,
                           "actions": [a.__dict__.copy() for a in response.actions],
                           "proposal": deepcopy(response.proposal), "finish": deepcopy(response.finish)})
            assistant_message = public[-1]
            if response.actions:
                for index, action in enumerate(response.actions):
                    if tool_calls >= bounds["tools"]:
                        stop = "TOOL_BUDGET"
                        break
                    tool_calls += 1
                    action.id = action.id or f"call-{steps}-{index}"
                    assistant_message["actions"][index]["id"] = action.id
                    counts[action.name] += 1
                    effect = domain.effect(action.name)
                    fingerprint = sha({"name": action.name, "arguments": action.arguments})
                    repeated[fingerprint] += 1
                    before = deepcopy(environment.snapshot())
                    fault = next((f["mode"] for f in task["faults"] if f["tool"] == action.name and f["occurrence"] == counts[action.name]), None)
                    applied, actual, underlying = False, False, None
                    if effect == "read" and repeated[fingerprint] > bounds["same_read"]:
                        result = {"content": "Repeated read budget exhausted", "error": True}
                        stop = "READ_BUDGET"
                    elif fault in {"timeout_before", "empty", "parameter_error"}:
                        applied = True
                        result = {"content": {"empty": "null", "timeout_before": "Tool response timed out; execution outcome unknown", "parameter_error": "Invalid arguments; check the public parameter schema"}[fault], "error": fault != "empty"}
                    else:
                        underlying = environment.invoke(action)
                        canonical(underlying)
                        actual = True
                        result = deepcopy(underlying)
                        if fault == "timeout_after":
                            applied = True
                            result = {"content": "Tool response timed out; execution outcome unknown", "error": True}
                    row = {"kind": "execution", "call": action.__dict__.copy(), "effect": effect,
                           "before": before, "after": deepcopy(environment.snapshot()), "result": result,
                           "underlying_result": underlying, "executed": actual, "fault": fault, "fault_applied": applied}
                    append(row)
                    public.append({"role": "tool", "content": result["content"], "error": bool(result.get("error")), "name": action.name, "tool_call_id": action.id})
                    customer.trigger("tool_result", f"/trace/{len(trace) - 1}", action.name, effect, not result.get("error", False), queue=True)
                    if stop in {"READ_BUDGET", "TOOL_BUDGET"}:
                        break
                if stop in {"READ_BUDGET", "TOOL_BUDGET"}:
                    break
            else:
                proposed = domain.proposal(response)
                if proposed is not None:
                    offered.append(sha(proposed))
                answer = customer.reply(response, f"/trace/{len(trace) - 1}")
                if answer is None:
                    stop = "FINISH"
                    break
                user_turns += 1
                if user_turns > bounds["user_turns"]:
                    stop = "USER_TURN_BUDGET"
                    break
                user(answer)
                if answer["text"] == "yes":
                    amendment = customer.trigger("confirmation", f"/trace/{len(trace) - 1}")
                    if amendment:
                        user(amendment)
    except AgentFailure as exc:
        model_error, stop = type(exc).__name__, "AGENT_PROTOCOL_FAILURE"
    except Exception as exc:
        error, stop = type(exc).__name__, "ERROR"
    raw = {"schema": "goalbench-episode-v2", "task_id": task["id"], "task_sha256": sha(task),
           "domain": task["domain"], "system": agent_name, "sample": sample, "mode": registry.adapters[agent_name]["mode"],
           "initial_state": initial, "final_state": deepcopy(environment.snapshot()), "trace": trace,
           "user_events": customer.events, "stop_reason": stop, "error_type": error, "model_error_type": model_error,
           "runtime": {"model_calls": raw_calls}, "cost": {"decision_calls": steps, "all_tool_calls": tool_calls,
           "user_turns": user_turns, "elapsed_seconds": time.perf_counter() - start, "tokens": None, "money": None}}
    raw["cost"].update(backend_proposals=len(raw_calls), repeated_proposals=len(offered) - len(set(offered)))
    if output:
        save(Path(output) / "episode.json", raw)
        save(Path(output) / "evidence.json", {"episode_sha256": file_sha(Path(output) / "episode.json"),
                                              "trace": [{"pointer": f"/trace/{i}", "sha256": sha(row)} for i, row in enumerate(trace)]})
    return raw


def score(task, raw, registry):
    domain = registry.domain(task["domain"])
    if raw["task_sha256"] != sha(task) or raw.get("error_type"):
        reason = "Task binding mismatch" if raw["task_sha256"] != sha(task) else "Infrastructure/adapter error: " + raw["error_type"]
        checks = {k: check("ERROR", reason, ["/task_sha256", "/error_type"], CORE_VERSION) for k in domain.check_names}
    else:
        try:
            checks = domain.score(task, deepcopy(raw))
        except Exception as exc:
            checks = {k: check("ERROR", "Evaluator exception: " + type(exc).__name__, ["/trace"], CORE_VERSION) for k in domain.check_names}
    invalid = not isinstance(checks, dict) or set(checks) != set(domain.check_names)
    if not invalid:
        invalid = any(not isinstance(v, dict) or v.get("status") not in STATUSES or not isinstance(v.get("reason"), str)
                      or not isinstance(v.get("evidence"), list) or not isinstance(v.get("evaluator_version"), str) or not v["evaluator_version"] for v in checks.values())
    if invalid:
        checks = {k: check("ERROR", "Evaluator output contract violated", ["/trace"], CORE_VERSION) for k in domain.check_names}
    previous, continuous = raw["initial_state"], True
    for row in raw["trace"]:
        if row["kind"] == "execution":
            continuous = continuous and row["before"] == previous
            previous = row["after"]
    continuous = continuous and previous == raw["final_state"]
    required_events = {e["id"] for e in task["events"]}
    delivered = {r["event_id"] for r in raw["trace"] if r["kind"] == "user" and r.get("event_id")}
    prefix = "ERROR" if raw.get("error_type") or raw["task_sha256"] != sha(task) else None
    checks["core.bounded_completion"] = check(prefix or ("PASS" if raw["stop_reason"] == "FINISH" else "FAIL"), "Completion inside frozen resource bounds", ["/stop_reason"], CORE_VERSION)
    checks["core.evidence_continuity"] = check(prefix or ("PASS" if continuous else "FAIL"), "Continuous execution snapshots; business side effects scored by domain", ["/trace", "/final_state"], CORE_VERSION)
    checks["core.event_coverage"] = check(prefix or ("PASS" if required_events <= delivered else "FAIL"), "Declared scenario events were delivered", ["/trace", "/user_events"], CORE_VERSION)
    return {"task_id": task["id"], "domain": task["domain"], "system": raw["system"], "sample": raw["sample"],
            "mode": raw["mode"], "split": task["split"], "review": task["review"], "checks": checks, "cost": raw["cost"]}


def summarize(rows):
    from goalbench.reporting import summarize as aggregate
    # Never mix domain-specific business checks into one cross-domain score.
    groups = {d: aggregate([r for r in rows if r["domain"] == d]) for d in sorted({r["domain"] for r in rows})}
    for domain, report in groups.items():
        report["scope"] = "DOMAIN_SPECIFIC:" + domain
        for system, stats in report["systems"].items():
            costs = [r["cost"] for r in rows if r["domain"] == domain and r["system"] == system]
            for name in ("decision_calls", "backend_proposals", "user_turns"):
                stats["cost_totals"][name] = sum(c[name] for c in costs) if all(name in c for c in costs) else None
    modes = sorted({r["mode"] for r in rows})
    return {"version": VERSION, "domains": groups, "human_gold": False, "composite_score": None,
            "paid_calls": 0 if modes == ["SCRIPTED_ENGINEERING"] else None, "modes": modes,
            "scope": "DOMAIN_SEPARATED_NO_AGGREGATE_MODEL_RANKING"}


def run(envelope, output, registry):
    plan = envelope["plan"]
    bindings = registry.binding({t["domain"] for t in plan["tasks"]}, plan["agents"])
    if sha(plan) != envelope["sha256"] or sources() != plan["sources"] or bindings != plan["plugins"]:
        raise ValueError("Frozen source/config/plugin binding changed")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", envelope)
    modes = sorted({registry.adapters[a]["mode"] for a in plan["agents"]})
    save(root / "manifest.json", {"version": VERSION, "plan_sha256": envelope["sha256"], "python": platform.python_version(),
                                 "modes": modes, "paid_calls": 0 if modes == ["SCRIPTED_ENGINEERING"] else None, "bindings": bindings})
    rows = []
    for index, target in enumerate(plan["runs"]):
        task = next(t for t in plan["tasks"] if t["id"] == target["task_id"])
        folder = root / f"{index:03d}-{task['id']}-{target['agent']}-s{target['sample']}"
        folder.mkdir()
        try:
            raw = execute(task, target["agent"], target["sample"], registry, plan["limits"], folder)
        except Exception as exc:
            # Preserve initialization failure in the frozen matrix denominator.
            from goalbench.io import read
            if (folder / "episode.json").exists():
                raw = read(folder / "episode.json")
            else:
                raw = {"schema": "goalbench-episode-v2", "task_id": task["id"], "task_sha256": sha(task), "domain": task["domain"],
                       "system": target["agent"], "sample": target["sample"], "mode": registry.adapters[target["agent"]]["mode"],
                       "initial_state": None, "final_state": None, "trace": [], "user_events": [], "stop_reason": "ERROR",
                       "error_type": type(exc).__name__, "cost": {}, "runtime": {"model_calls": []}}
                save(folder / "episode.json", raw)
                save(folder / "evidence.json", {"episode_sha256": file_sha(folder / "episode.json"), "trace": []})
        evaluated = score(task, raw, registry)
        evaluated["episode"] = folder.name + "/episode.json"
        evaluated["episode_sha256"] = file_sha(folder / "episode.json")
        save(folder / "score.json", evaluated)
        rows.append(evaluated)
        print(f"{index + 1}/{len(plan['runs'])} {task['id']} {target['agent']} {raw['stop_reason']}", flush=True)
    save(root / "scores.json", rows)
    save(root / "summary.json", summarize(rows))
    save(root / "checksums.json", {p.relative_to(root).as_posix(): file_sha(p) for p in sorted(root.rglob("*")) if p.is_file()})
    return summarize(rows)
