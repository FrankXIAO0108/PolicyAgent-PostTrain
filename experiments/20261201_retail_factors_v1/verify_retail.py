"""Read-only independent audit of frozen, local GoalBench Retail engineering episodes.

Uses the original benchmark kernel, released rule proposer/controller and pinned
tau2 tools directly. It does not import the study's intervention or replay modules.
Use --write-report NEW_PATH to save the recomputation without overwriting evidence.
"""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark_release"))
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

# Both benchmark packages are imported from the frozen in-repository release.
from loguru import logger  # noqa: E402
logger.disable("tau2")

from goalbench.adapters import PublicRuleProposer  # noqa: E402
from goalbench.environment import binding as upstream_binding  # noqa: E402
from goalbench.io import file_sha, read, sha  # noqa: E402
from goalbench_next.adapters.retail import RetailControllerAdapter, RetailRuleAdapter  # noqa: E402
from goalbench_next.contracts import Decision  # noqa: E402
from goalbench_next.domains.retail import RetailDomain  # noqa: E402
from goalbench_next.kernel import execute, score  # noqa: E402
from goalbench_next.registry import Registry  # noqa: E402
from tau2.data_model.message import ToolCall  # noqa: E402
from tau2.domains.retail.data_model import RetailDB  # noqa: E402
from tau2.domains.retail.environment import get_environment  # noqa: E402


PIN = "58e5e1ace69302e6982d27014569c03e0ffccdd2"
CONFIG_SHA = "8985f3dc138ba8de8814d252a3b77d897ae52f65b123102998fbc328ffdc59cd"
PRODUCT = "get_product_details"


def require(test, message):
    if not test:
        raise ValueError(message)


def native(task):
    env = get_environment()
    env.tools.db = RetailDB.model_validate(deepcopy(task["payload"]["environment"]["db"]))
    return env


def snapshot(env):
    return env.tools.db.model_dump(mode="json")


def allowed(schemas, access):
    return [s for s in schemas if access == "all" or s["function"]["name"] != PRODUCT]


def registry_for(access, role):
    class Domain(RetailDomain):
        def public_interface(self, env):
            policy, schemas = super().public_interface(env)
            return policy, allowed(schemas, access)

    class Adapter:
        def __init__(self):
            self.agent = RetailControllerAdapter() if role == "proposer_with_controller" else RetailRuleAdapter()
            require(type(self.agent.backend) is PublicRuleProposer, "unexpected proposer")

        def step(self, obs):
            decision = self.agent.step(obs)
            names = sorted(s["function"]["name"] for s in obs.tools)
            proposed = [dict(id=a.id, name=a.name, arguments=a.arguments) for a in decision.actions]
            denied = [a for a in proposed if a["name"] not in names]
            decision.audit["tool_gate"] = {"offered": names, "denied_actions": denied, "proposed": proposed}
            if denied:
                return Decision(text="A required tool is unavailable.",
                                finish={"outcome": "tool_unavailable"}, audit=decision.audit)
            return decision

    reg = Registry()
    reg.add_domain(Domain())
    reg.add_adapter("retail-ablation", Adapter, "independent-verification", supports=["retail"], mode="SCRIPTED_ENGINEERING")
    return reg


def actions(items):
    return [[a["name"], a["arguments"]] for a in items]


def semantic(task, raw, statuses, names):
    decisions, refs, steps = [], {}, []
    counts = Counter()
    for item in raw["trace"]:
        kind = item["kind"]
        if kind == "user":
            steps.append(["user", item["text"], item["event_id"]])
        elif kind == "assistant":
            d = item["data"]
            audit = d["audit"]
            gate = audit["tool_gate"]
            require(gate["offered"] == names, "runtime advertised tool set")
            proposed = gate["proposed"]
            denied = [a for a in proposed if a["name"] not in names]
            require(actions(gate["denied_actions"]) == actions(denied), "unavailable tool gate")
            require(actions(d["actions"]) == ([] if denied else actions(proposed)), "permitted dispatch")
            for a in d["actions"]:
                require(a["id"] not in refs and a["name"] in names, "call id or permitted tool")
                refs[a["id"]] = len(refs)
            calls = audit.get("model_calls", [])
            require(all(c["source"] == "SCRIPTED_ENGINEERING" for c in calls), "model calls in scripted agent")
            counts["controller_events"] += len(audit.get("controller_events", []))
            counts["proposer_calls"] += len(calls)
            counts["decision_calls"] += 1
            counts["denied_requests"] += len(denied)
            decisions.append([d["text"], actions(proposed), actions(denied), d["proposal"], d["finish"]])
            steps.append(["decision", decisions[-1]])
        elif kind == "execution":
            a = item["call"]
            require(a["id"] in refs and a["name"] in names, "unbound or unavailable call")
            steps.append(["call", refs[a["id"]], a["name"], a["arguments"], sha(item["before"]), sha(item["after"]),
                          item["result"], item["underlying_result"], item["executed"], item["fault"], item["fault_applied"]])
            counts["product_calls"] += int(item["executed"] and a["name"] == PRODUCT)
            counts["executed_tool_calls"] += int(item["executed"])
            counts["db_mutations"] += int(item["before"] != item["after"])
        else:
            raise ValueError("Unexpected event kind")
    require(raw["cost"]["decision_calls"] == counts["decision_calls"]
            and raw["cost"]["backend_proposals"] == counts["proposer_calls"], "decision denominators")
    require(raw["error_type"] is None and raw["mode"] == "SCRIPTED_ENGINEERING" and raw["task_sha256"] == sha(task), "task binding")
    return sha([task["id"], steps, raw["initial_state"], raw["final_state"], raw["user_events"], raw["stop_reason"], statuses]), counts


def ground_execution(task, raw, bounds, names):
    """Replay each tool through upstream directly, recomputing both actual and observed receipts."""
    env = native(task)
    require(snapshot(env) == raw["initial_state"], "fixture DB differs from initial state")
    occurrence, repeating = Counter(), Counter()
    mutations = applied = 0
    for row in raw["trace"]:
        if row["kind"] != "execution":
            continue
        call = row["call"]
        name, args = call["name"], call["arguments"]
        require(name in names and snapshot(env) == row["before"], "before-state or tool access mismatch")
        occurrence[name] += 1
        fp = sha([name, args])
        repeating[fp] += 1
        fault = next((f["mode"] for f in task["faults"] if f["tool"] == name and f["occurrence"] == occurrence[name]), None)
        is_read = name.startswith("get_") or name.startswith("find_")
        executed = faulted = False
        original = None
        if is_read and repeating[fp] > bounds["same_read"]:
            observed = {"content": "Repeated read budget exhausted", "error": True}
        elif fault in {"empty", "timeout_before", "parameter_error"}:
            msg = {"empty": "null", "timeout_before": "Tool response timed out; execution outcome unknown",
                   "parameter_error": "Invalid arguments; check the public parameter schema"}[fault]
            observed, faulted = {"content": msg, "error": fault != "empty"}, True
        else:
            receipt = env.get_response(ToolCall(id=call["id"], name=name, arguments=args))
            original = {"content": receipt.content, "error": bool(receipt.error)}
            observed = original
            executed = True
            if fault == "timeout_after":
                observed, faulted = {"content": "Tool response timed out; execution outcome unknown", "error": True}, True
        require([executed, fault, faulted, original, observed] ==
                [row["executed"], row["fault"], row["fault_applied"], row["underlying_result"], row["result"]],
                "fault or underlying/visible receipt mismatch")
        require(snapshot(env) == row["after"], "post-action DB mismatch")
        mutations += int(row["before"] != row["after"])
        applied += int(executed)
    require(snapshot(env) == raw["final_state"], "terminal DB mismatch")
    return applied, mutations


def verify(output, suite):
    cfg = read(output / "input_config.json")
    require(file_sha(output / "input_config.json") == CONFIG_SHA and file_sha(suite) == cfg["suite_sha256"],
            "study protocol or suite digest")
    runtime = read(output / "runtime_binding.json")
    native_binding = upstream_binding()
    require(runtime["upstream_commit"] == native_binding["commit"] == PIN
            and runtime["policy_sha256"] == native_binding["policy_sha256"]
            and runtime["upstream_source_files"] == native_binding["sources"], "upstream source, policy or Git binding")
    full = [t for t in read(suite) if t["domain"] == "retail" and t["split"] == "dev"]
    require([t["id"] for t in full] == cfg["task_ids"], "complete ordered Retail development suite")
    with tarfile.open(output / "source_snapshot.tar.gz") as tar:
        source_files = {m.name: hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar}
    detail = {"schema_version": "retail-ablation-independent-check-v1",
              "scope": "Fresh declared GoalBench kernel, independent tool filter around the two released public adapters; "
                       "per-step direct pinned tau2 environment replay including visible fault handling, full state and scorer. "
                       "Call IDs normalized by earlier action ordinal. Timing excluded from paired equality.",
              "input_config_sha256": CONFIG_SHA, "source_archive_sha256": file_sha(output / "source_snapshot.tar.gz"),
              "suite_sha256": cfg["suite_sha256"], "runtime_binding_sha256": file_sha(output / "runtime_binding.json"),
              "upstream_commit": PIN, "verified_upstream_files": len(native_binding["sources"]),
              "comparison_sha256": {}, "conditions": []}
    summaries = {}
    for kind, factor, levels in [("tool", "tools.access", cfg["tool_levels"]), ("agent_role", "agent_role", cfg["role_levels"])]:
        root = output / kind
        report_file = root / "report/comparison.json"
        report = read(report_file)
        detail["comparison_sha256"][kind] = file_sha(report_file)
        require(report["design"]["factors"] == [factor] and set(report["levels"]) == set(levels)
                and report["design"]["source"]["source_sha256"] == source_files, "controlled design and sealed sources")
        for record in sorted(report["runs"], key=lambda x: x["variant"]):
            variant = record["variant"]
            access = variant if kind == "tool" else "all"
            role = variant if kind == "agent_role" else "proposer_only"
            path = root / "runs" / record["run_id"]
            manifest, result = read(path / "manifest.json"), read(path / "result.json")
            require(result["run_id"] == record["run_id"] and result["manifest_sha256"] == file_sha(path / "manifest.json")
                    and result["result_sha256"] == record["result_sha256"] == sha({k: v for k, v in result.items() if k != "result_sha256"})
                    and manifest["config_sha256"] == sha(manifest["config"]) and result["status"] == "COMPLETED",
                    "run identity and evidence bindings")
            for name, h in result["artifacts"].items():
                require(file_sha(path / name) == h, "run artifact hash")
            stored = read(path / "condition.json")
            require((stored["tool_access"], stored["agent_role"]) == (access, role), "intervention level")
            registry = registry_for(access, role)
            names = sorted(s["function"]["name"] for s in registry.domain("retail").public_interface(
                registry.domain("retail").create(full[0]))[1])
            require(names == stored["offered_tools"] and ((PRODUCT in names) == (access == "all")), "observed tool set")
            results, total = {}, Counter()
            by_check = {}
            with gzip.open(path / stored["raw_file"], "rt", encoding="utf-8") as stream:
                for task, line in zip(full, stream, strict=True):
                    ref = json.loads(line)
                    raw = ref["episode"]
                    require(raw["task_id"] == task["id"], "episode order")
                    check = score(task, deepcopy(raw), registry)
                    require(check == ref["score"], "external GoalBench verdict differs")
                    statuses = {k: v["status"] for k, v in check["checks"].items()}
                    require("ERROR" not in statuses.values(), "unexpected evaluator failure")
                    for key, status in statuses.items():
                        by_check.setdefault(key, Counter())[status] += 1
                    a, b = ground_execution(task, raw, cfg["limits"], names)
                    fingerprint, counters = semantic(task, raw, statuses, names)
                    require((a, b) == (counters["executed_tool_calls"], counters["db_mutations"]), "native activity counts")
                    if access != "all":
                        require(counters["product_calls"] == 0, "removed tool executed")
                    if role == "proposer_only":
                        require(counters["controller_events"] == 0, "unexpected controller role")
                    fresh = execute(task, "retail-ablation", cfg["seed"], registry, cfg["limits"])
                    fresh_checks = {k: v["status"] for k, v in score(task, fresh, registry)["checks"].items()}
                    fresh_fingerprint, fresh_counts = semantic(task, fresh, fresh_checks, names)
                    require(fingerprint == fresh_fingerprint and counters == fresh_counts, "fresh agent/runtime differs: " + task["id"])
                    results[task["id"]] = {"fingerprint": fingerprint, "terminal": statuses["retail.terminal"],
                                           "product_calls": counters["product_calls"], "blocked": counters["denied_requests"],
                                           "authorization": statuses["retail.authorization_policy"], "stop": raw["stop_reason"]}
                    total += counters
            require(by_check == stored["checks_by_status"], "check denominators")
            original = stored["metrics"]
            term = by_check["retail.terminal"]
            n_pass, n_decided = term["PASS"], term["PASS"] + term["FAIL"]
            require((original["task_count"], original["terminal_pass_tasks"], original["terminal_decided_tasks"],
                     original["terminal_review_tasks"], original["terminal_pass_rate"]) ==
                    (len(full), n_pass, n_decided, term["REVIEW"], (n_pass / n_decided if n_decided else None)), "terminal metrics")
            for key in ("proposer_calls", "decision_calls", "controller_events", "executed_tool_calls", "db_mutations"):
                require(total[key] == original[key], key)
            require(original["unavailable_tool_requests"] == total["denied_requests"], "denied tool count")
            require(all(record["values"][k] == v for k, v in original.items()), "reported run metrics")
            if role == "proposer_with_controller":
                require(total["controller_events"] > 0, "controller intervention never observed")
            summaries[(kind, variant)] = results
            detail["conditions"].append({"kind": kind, "variant": variant, "run_id": record["run_id"],
                "result_sha256": result["result_sha256"], "raw_file_sha256": file_sha(path / stored["raw_file"]),
                "fresh_episodes_verified": len(results), "trace_semantics_sha256": sha(results),
                "terminal": dict(term), "authorization": dict(by_check["retail.authorization_policy"]),
                "counts": dict(total)})
    plain, masked = summaries["tool", "all"], summaries["tool", "without_product_details"]
    controlled = summaries["agent_role", "proposer_with_controller"]
    require(plain == summaries["agent_role", "proposer_only"], "baseline traces differ across experiments")
    detail["common_baseline_tasks_verified"] = len(plain)
    detail["product_lookup_tasks"] = [task for task in plain if plain[task]["product_calls"]]
    detail["blocked_tasks"] = [task for task in masked if masked[task]["blocked"]]
    detail["tool_behavior_changed_tasks"] = [task for task in plain if plain[task]["fingerprint"] != masked[task]["fingerprint"]]
    detail["tool_terminal_changes"] = {k: [plain[k]["terminal"], masked[k]["terminal"]] for k in plain
                                        if plain[k]["terminal"] != masked[k]["terminal"]}
    detail["role_terminal_changes"] = {k: [plain[k]["terminal"], controlled[k]["terminal"]] for k in plain
                                        if plain[k]["terminal"] != controlled[k]["terminal"]}
    detail["role_behavior_changed_tasks"] = [k for k in plain if plain[k]["fingerprint"] != controlled[k]["fingerprint"]]
    return detail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--suite", type=Path, default=ROOT / "benchmark_release/modular_data/tasks.v2.json")
    parser.add_argument("--write-report", type=Path)
    args = parser.parse_args()
    doc = verify(args.archive.resolve(), args.suite.resolve())
    if args.write_report:
        with args.write_report.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(doc, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    for entry in doc["conditions"]:
        print(entry["kind"], entry["variant"], entry["terminal"], entry["counts"])
