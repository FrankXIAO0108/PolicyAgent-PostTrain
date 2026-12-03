"""Read provider accounting without treating missing receipts as free model calls."""
import hashlib
import json
import math
import re
from pathlib import PureWindowsPath

from contracts.provenance import PIN
from .trajectory import Accounting


def _amount(value):
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ValueError("Invalid recorded USD amount")
    return value


def _matches(actual, expected):
    return actual is not None and expected is not None and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)


def _judge(path, envelope, run, agent, user):
    directory = path.parent
    hashes = {}
    task = str(run["task_id"])
    sim = run["id"]
    if (path.name != "returned_results.json" or len(envelope["simulations"]) != 1
            or not re.fullmatch(r"[\w-]+", task) or not re.fullmatch(r"[\w-]+", sim)
            or directory.name != f"task_{task}"):
        return None, hashes

    def receipt(file):
        raw = file.read_bytes()
        hashes[file.relative_to(directory).as_posix()] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    summary_file, judge_file = directory / "summary.json", directory / "judge_stats.json"
    if not summary_file.is_file() or not judge_file.is_file():
        return None, hashes
    summary = receipt(summary_file)
    raw_source = PureWindowsPath(summary.get("raw_results_path") or "").parts[-2:]
    if (str(summary.get("task_id")) != task or summary.get("simulation_count") != 1 or
            raw_source != (directory.name, path.name) or
            any(v is not None and not _matches(v, _amount(summary.get(k))) for k, v in
                (("agent_cost_usd", agent), ("user_cost_usd", user)))):
        raise ValueError("Task cost summary does not bind the source simulation")
    stats = receipt(judge_file)
    calls = stats["judge_calls"]
    if (not isinstance(calls, list) or
            any(type(n) is not int or n != len(calls) for n in (
                summary["judge_call_count"], stats["judge_call_count"], stats["judge_log_file_count"]))):
        raise ValueError("Incomplete judge receipt inventory")
    debug = directory / "tau2_artifacts" / "artifacts" / f"task_{task}" / f"sim_{sim}" / "llm_debug"
    files = {f.name: f for f in debug.glob("*nl_assertions_eval*.json")}
    names = [PureWindowsPath(c["file"]).name for c in calls]
    if len(set(names)) != len(names) or set(names) != set(files):
        raise ValueError("Judge receipts do not match the simulation-specific inventory")
    if not calls and (not debug.is_dir() or (run.get("reward_info") or {}).get("nl_assertions") != []):
        return None, hashes
    costs = []
    for entry, name in zip(calls, names, strict=True):
        log = receipt(files[name])
        if (log.get("call_name") != "nl_assertions_eval" or not log.get("call_id")
                or entry.get("call_id") != log["call_id"] or entry.get("call_name") != log["call_name"]):
            raise ValueError("Judge receipt identity mismatch")
        amount = _amount((log.get("response") or {}).get("cost"))
        if amount is None:
            return None, hashes  # The historical aggregator could substitute zero here.
        if not _matches(amount, _amount(entry.get("cost_usd"))):
            raise ValueError("Judge cost differs from the original response")
        costs.append(amount)
    total = math.fsum(costs)
    if any(not _matches(total, _amount(v)) for v in (stats["judge_cost_usd"], summary["judge_cost_usd"])):
        raise ValueError("Judge ledger total mismatch")
    if agent is not None and user is not None and not _matches(agent + user + total, _amount(summary["total_model_cost_usd"])):
        raise ValueError("Episode full cost disagrees with the three role receipts")
    return total, hashes


def account(path, envelope, run):
    agent, user = _amount(run.get("agent_cost")), _amount(run.get("user_cost"))
    judge, receipts = _judge(path, envelope, run, agent, user)
    info = envelope.get("info") or {}
    tasks = [t for t in envelope.get("tasks", []) if str(t.get("id")) == str(run["task_id"])]
    default_start = (info.get("git_commit") == PIN and run.get("mode") == "half_duplex" and len(tasks) == 1
                     and (info.get("user_info") or {}).get("implementation") == "user_simulator"
                     and not (tasks[0].get("initial_state") or {}).get("message_history"))
    messages = openers = 0
    counts = {"prompt_tokens": 0, "completion_tokens": 0}
    observed = counts.copy()
    for index, msg in enumerate(run["messages"]):
        if msg.get("role") != "assistant":
            continue
        messages += 1
        usage = msg.get("usage")
        # Pinned tau2.orchestrator.orchestrator.DEFAULT_FIRST_AGENT_MESSAGE is emitted
        # by the orchestrator when there is no initial dialogue. It does not call an LM.
        if (index == 0 and default_start and msg.get("turn_idx") == 0 and usage is None
                and msg.get("cost") == 0 and not msg.get("tool_calls") and not msg.get("is_audio")
                and msg.get("content") == "Hi! How can I help you today?"):
            openers += 1
            continue
        if usage is not None and not isinstance(usage, dict):
            raise ValueError("Invalid agent token receipt")
        for key in counts:
            n = (usage or {}).get(key)
            if n is not None:
                if type(n) is not int or n < 0:
                    raise ValueError("Invalid provider token count")
                counts[key] += n
                observed[key] += 1
    def complete(key):
        return counts[key] if observed[key] == messages - openers else None
    evidence = Accounting(agent_cost_usd=agent, user_cost_usd=user, judge_cost_usd=judge, agent_messages=messages,
                          fixed_openers=openers, measured_input_calls=observed["prompt_tokens"],
                          measured_output_calls=observed["completion_tokens"], known_input_tokens=counts["prompt_tokens"],
                          known_output_tokens=counts["completion_tokens"], receipt_hashes=receipts)
    return evidence, {"cost_usd": math.fsum((agent, user, judge)) if None not in (agent, user, judge) else None,
                      "input_tokens": complete("prompt_tokens"), "output_tokens": complete("completion_tokens")}
