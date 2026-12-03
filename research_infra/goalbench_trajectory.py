"""Privacy-preserving research projection of the frozen GoalBench Retail envelope."""
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
import re

from contracts.provenance import digest
from .retail_ablation import DEFAULT_SUITE, SYNTHETIC_SUITE_DIGEST, _describe
from .tracker import read_json, read_run
from .trajectory import ImportedEpisode, ImportedStep, check_unique

CHECKS = {f"retail.{name}" for name in (
    "terminal", "required_actions", "goal_tracking", "authorization_policy", "state_integrity",
    "fault_recovery", "final_facts", "bounded_completion", "proposal_policy",
)} | {"core.bounded_completion", "core.evidence_continuity", "core.event_coverage"}


@lru_cache(maxsize=1)
def _tasks():
    suite = read_json(DEFAULT_SUITE)
    if digest(suite) != SYNTHETIC_SUITE_DIGEST:
        raise ValueError("GoalBench synthetic suite identity mismatch")
    return {t["id"]: t for t in suite if t["domain"] == "retail" and t["split"] == "dev"}


def _steps(trace):
    receipts = {}
    for i, row in enumerate(trace):
        if row["kind"] == "execution":
            cid = row["call"]["id"]
            if cid in receipts or type(row["executed"]) is not bool:
                raise ValueError("Ambiguous execution receipt")
            receipts[cid] = i, row
    steps, calls = [], set()
    for i, row in enumerate(trace):
        if row["kind"] != "assistant":
            continue
        data = row["data"]
        gate = data["audit"]["tool_gate"]
        denied = gate["denied_actions"]
        if denied and data["actions"]:
            raise ValueError("Denied proposal also has an issued call")
        actions = data["actions"] or denied
        pointer = f"/episode/trace/{i}/data"
        if not actions:
            steps.append(ImportedStep(step_id=len(steps), action_id=f"a{len(steps)}", action="message", source_pointer=pointer))
        for j, action in enumerate(actions):
            name, cid = action["name"], action["id"]
            if not re.fullmatch("[a-z_]{1,64}", name) or cid in calls:
                raise ValueError("Invalid tool name or duplicate call identity")
            calls.add(cid)
            receipt = receipts.pop(cid, None)
            source = f"{pointer}/actions/{j}"
            receipt_pointer = None
            if denied:
                if name in gate["offered"] or receipt:
                    raise ValueError("Unavailable proposal has an incompatible receipt")
                source, status = f"{pointer}/audit/tool_gate/denied_actions/{j}", "unavailable"
            elif name not in gate["offered"]:
                raise ValueError("Issued unadvertised tool")
            elif receipt is None:
                status = "no_receipt"
            else:
                k, recorded = receipt
                if k <= i or recorded["call"] != action:
                    raise ValueError("Tool receipt does not bind the earlier proposed action")
                receipt_pointer = f"/episode/trace/{k}"
                status = "executed" if recorded["executed"] else "intercepted"
            steps.append(ImportedStep(step_id=len(steps), action_id=f"a{len(steps)}", action="tool", tool_name=name,
                                      source_pointer=source, receipt_pointer=receipt_pointer, execution=status))
    if receipts:
        raise ValueError("Unbound execution in Retail trace")
    return steps


def _context(path, file_hash):
    directory = path.parent
    condition_path = directory / "condition.json"
    has_manifest = (directory / "manifest.json").is_file()
    if not condition_path.exists() and not has_manifest:
        return "goalbench-" + file_hash[:20], None
    condition = read_json(condition_path)
    if (condition["schema_version"] != "retail-intervention-v1" or condition["raw_sha256"] != file_hash
            or condition["raw_file"] != path.name):
        raise ValueError("GoalBench source checksum or condition mismatch")
    if not has_manifest:
        return "goalbench-" + file_hash[:20], condition
    run = read_run(directory)
    artifacts = (run.get("result") or {}).get("artifacts", {})
    if run["status"] != "COMPLETED" or artifacts.get(path.name) != file_hash or "condition.json" not in artifacts:
        raise ValueError("GoalBench inputs missing from the frozen research run")
    settings = run["manifest"]["config"]["settings"]
    if ((condition["tool_access"], condition["agent_role"], condition["task_ids"]) !=
            (settings["tools"]["access"], settings["agent_role"], settings["task_ids"])):
        raise ValueError("Condition and manifest disagree")
    return run["manifest"]["run_id"], condition


def read_archive(path, raw=None, file_hash=None):
    """Return (portable episode, native row) tuples for this public synthetic benchmark."""
    raw = path.read_bytes() if raw is None else raw
    file_hash = file_hash or hashlib.sha256(raw).hexdigest()
    run_id, condition = _context(path, file_hash)
    rows = []
    tasks = _tasks()
    for line, text in enumerate(gzip.decompress(raw).decode("utf-8-sig").split("\n"), 1):
        if not text.strip():
            continue
        item = json.loads(text)
        ep, scored = item["episode"], item["score"]
        task = tasks.get(ep["task_id"])
        if (task is None or ep.get("schema") != "goalbench-episode-v2" or ep["mode"] != "SCRIPTED_ENGINEERING"
                or ep["domain"] != "retail" or ep["task_sha256"] != digest(task) or scored["split"] != "dev"
                or ep["system"] != "retail-ablation" or scored["review"] != task["review"] or set(scored["checks"]) != CHECKS
                or type(ep["sample"]) is not int or ep["sample"] < 0 or ep["cost"] != scored["cost"]
                or any(ep[k] != scored[k] for k in ("task_id", "domain", "system", "sample", "mode"))):
            raise ValueError(f"GoalBench task, score or execution identity mismatch at line {line}")
        checks = {k: v["status"] for k, v in scored["checks"].items()}
        terminal = checks["retail.terminal"]
        role = condition["agent_role"] if condition else ep["system"]
        if condition:
            index = len(rows)
            if (index >= len(condition["tasks"]) or condition["task_ids"][index] != task["id"]
                    or _describe(task, ep, scored, condition["offered_tools"], role) != condition["tasks"][index]):
                raise ValueError("Per-task archived condition evidence mismatch")
        steps = _steps(ep["trace"])
        episode = ImportedEpisode(
            experiment_id=run_id, episode_id=f"{task['id']}/s{ep['sample']}", task_id=task["id"], model_name=role,
            benchmark="goalbench-retail-v2", task_category=task["capabilities"][0], steps=steps,
            task_success={"PASS": True, "FAIL": False}.get(terminal), termination_reason=ep["stop_reason"],
            source_sha256=file_hash, source_line=line, source_pointer="/episode", native_checks=checks,
            review_status=scored["review"],
            latency_seconds=ep["cost"]["elapsed_seconds"], cost_usd=0.0,  # SCRIPTED_ENGINEERING
        )
        rows.append((episode, item))
    check_unique(e for e, _ in rows)
    if not rows or (condition and len(rows) != len(condition["task_ids"])):
        raise ValueError("Incomplete GoalBench archive")
    return rows


def _differences(actual, expected, key, output):
    if actual != expected:
        output.append({"field": key, "actual_sha256": digest(actual), "recorded_sha256": digest(expected)})


def replay_archive(requests, path, step_id):
    """Called in an isolated process. Rebuild each requested prefix on real in-memory tools."""
    from goalbench_next.contracts import Action
    from goalbench_next.domains.retail import RetailDomain
    from goalbench.environment import binding
    from .trajectory import validate_episode

    archive = read_archive(path)
    native_hash = archive[0][0].source_sha256
    _, condition = _context(path, native_hash)
    live = binding()  # Refuses drift of pinned upstream or tracked worktree.
    if condition and (live["commit"] != condition["upstream_commit"] or live["policy_sha256"] != condition["retail_policy_sha256"]
                      or digest(live["sources"]) != condition["upstream_sources_sha256"]):
        raise ValueError("Pinned Retail environment differs from the archived execution")
    by_line = {ep.source_line: (ep, raw["episode"]) for ep, raw in archive}
    output = []
    for requested in requests:
        ep = validate_episode(requested)
        entry = by_line.get(ep.source_line)
        if entry is None or entry[0] != ep:
            raise ValueError("Episode disagrees with source projection")
        raw = entry[1]
        task = _tasks()[ep.task_id]
        # Only the recorded public, synthetic development fixture may be executed.
        domain = RetailDomain()
        env = domain.create(task)
        if env.snapshot() != raw["initial_state"]:
            raise ValueError("Initial DB state mismatch")
        selected = ep.steps if step_id is None else ep.steps[:step_id + 1]
        seen, per_tool = Counter(), Counter()
        clean = True
        for step in selected:
            diffs = []
            record = dict(experiment_id=ep.experiment_id, episode_id=ep.episode_id, step_id=step.step_id,
                          action_id=step.action_id, source_sha256=native_hash, source_line=ep.source_line,
                          source_pointer=step.source_pointer, receipt_pointer=step.receipt_pointer,
                          tool_reexecuted=False, prefix_matches=clean, differences=diffs)
            if step.receipt_pointer is None:
                record["status"] = "NOT_EXECUTED" if step.execution == "unavailable" else "RECORDED_ONLY"
            else:
                row = raw["trace"][int(step.receipt_pointer.rsplit("/", 1)[1])]
                call = row["call"]
                name = call["name"]
                per_tool[name] += 1
                fingerprint = digest([name, call["arguments"]])
                seen[fingerprint] += 1
                fault = next((f["mode"] for f in task["faults"] if f["tool"] == name and f["occurrence"] == per_tool[name]), None)
                _differences(env.snapshot(), row["before"], "before", diffs)
                underlying, applied = None, False
                if domain.effect(name) == "read" and condition and seen[fingerprint] > condition["limits"]["same_read"]:
                    visible = {"content": "Repeated read budget exhausted", "error": True}
                elif fault in {"timeout_before", "empty", "parameter_error"}:
                    applied = True
                    msg = {"empty": "null", "timeout_before": "Tool response timed out; execution outcome unknown",
                           "parameter_error": "Invalid arguments; check the public parameter schema"}[fault]
                    visible = {"content": msg, "error": fault != "empty"}
                else:
                    # For a standalone native file, never execute an operation
                    # for which the source does not record dispatch.
                    if not row["executed"] and condition is None:
                        raise ValueError("Unexecuted action needs the original condition bounds")
                    underlying = env.invoke(Action(**call))
                    visible = underlying
                    record["tool_reexecuted"] = True
                    if fault == "timeout_after":
                        applied = True
                        visible = {"content": "Tool response timed out; execution outcome unknown", "error": True}
                for key, actual in (("underlying_result", underlying), ("result", visible), ("after", env.snapshot()),
                                    ("executed", record["tool_reexecuted"]), ("fault", fault), ("fault_applied", applied)):
                    _differences(actual, row[key], key, diffs)
                record["status"] = "MATCH" if record["tool_reexecuted"] else "NOT_EXECUTED"
            if step_id is None and step.step_id == len(ep.steps) - 1:
                _differences(env.snapshot(), raw["final_state"], "final_state", diffs)
            if diffs:
                record["status"], clean = "MISMATCH", False
            if step_id is None or step.step_id == step_id:
                output.append(record)
    return output
