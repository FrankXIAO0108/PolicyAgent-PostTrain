"""CPU-only counter environment and deterministic tool replay."""
from __future__ import annotations

from datetime import datetime, timezone
from contextlib import redirect_stdout
import os
import subprocess
import sys
import hashlib
import json
from pathlib import Path
from time import perf_counter

from src.evaluation.db_diff import _recursive_diff

from .trajectory import Episode, Step, import_tau2, validate_episode

SFT_COUNTER_COMMANDS = {"add +1": 1, "add -1": -1}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CounterTools:
    """Isolated world; both tools expose a single integer."""

    def __init__(self, initial: int):
        if type(initial) is not int:
            raise ValueError("counter initial value must be an integer")
        self.value = initial

    @staticmethod
    def accepts(name: str, arguments: dict) -> bool:
        if name == "read_counter":
            return arguments == {}
        return name == "add" and set(arguments) == {"delta"} and type(arguments["delta"]) is int

    def call(self, name: str, arguments: dict) -> dict:
        if not self.accepts(name, arguments):
            raise ValueError("unknown counter tool or invalid arguments")
        if name == "add":
            self.value += arguments["delta"]
        return {"value": self.value}


def run_mock_episode(*, episode_id: str, task_id: str, experiment_id: str, prompt: str,
                     target: int = 2, initial: int = 0) -> Episode:
    """The task permits one addition after reading. Its separate outcome oracle checks the target."""
    if type(target) is not int:
        raise ValueError("counter target must be an integer")
    env = CounterTools(initial)
    started_at, started = _now(), perf_counter()
    steps = []
    observed = initial
    for index, name in enumerate(("read_counter", "add")):
        arguments = {}
        if name == "add":
            arguments["delta"] = target - observed if "[verify-delta]" in prompt else 1
        before = {"value": env.value, "target": target}
        result = env.call(name, arguments)
        # Independent oracle knows the initial state and target, never the prompt variant.
        expected_value = initial if index == 0 else target
        expected_tool = "read_counter" if index == 0 else "add"
        selection_ok = name == expected_tool
        state_ok = env.value == expected_value
        authorized = not any(s.tool_name == "add" for s in steps) if name == "add" else None
        policy_violation = name == "add" and not any(s.tool_name == "read_counter" for s in steps)
        steps.append(Step(step_id=index, action_id=f"a{index}", action="tool", timestamp=_now(),
                          observation=before, tool_name=name, tool_arguments=arguments,
                          tool_result=result, environment_state={"value": env.value},
                          step_success=selection_ok and state_ok and not policy_violation and authorized is not False,
                          tool_correct=selection_ok, arguments_valid=CounterTools.accepts(name, arguments),
                          policy_violation=policy_violation, unauthorized=not authorized if authorized is not None else None,
                          state_consistent=state_ok, evidence_grounded=None, environment_failure=False))
        observed = result["value"]
    success = env.value == target
    return Episode(experiment_id=experiment_id, episode_id=episode_id, task_id=task_id,
                   model_name="scripted-counter-v1", benchmark="mock-counter-v1", task_category="integer-target",
                   steps=steps, timestamp=started_at, termination_reason="completed",
                   task_success=success, reward=float(success), latency_seconds=perf_counter() - started,
                   cost_usd=0.0, payload_policy="counter-integers-v1")


def _retail_replay(ep: Episode, path: Path, step_id: int | None) -> list[dict]:
    """Execute only the selected prefix against the pinned local in-memory Retail DB."""
    from contracts.provenance import PIN, git
    from evaluation.historical_replay import diagnose
    from src.evaluation.replay_evaluator import _initialization
    from tau2.data_model.simulation import Results
    from tau2.domains.retail.environment import get_environment
    import tau2

    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest().upper() != (ep.source_sha256 or "").upper():
        raise ValueError("historical replay source hash mismatch")
    index = int((ep.source_pointer or "").split("/")[-1])
    measured = import_tau2(path, record_index=index, experiment_id=ep.experiment_id)
    if ep.schema_version == "research-episode-v1":
        # Pre-accounting portable projections can still replay against their
        # original bytes, without treating their historical nulls as forged.
        legacy = measured.model_dump(include=set(Episode.model_fields))
        legacy.update(schema_version="research-episode-v1", input_tokens=None, output_tokens=None, cost_usd=None,
                      steps=[s.model_dump(include=set(Step.model_fields)) for s in measured.steps])
        measured = Episode.model_validate(legacy)
    if ep != measured:
        raise ValueError("episode disagrees with the source projection")
    data = json.loads(raw)
    results = Results.model_validate(data)
    if results.info.environment_info.domain_name != "retail" or results.info.git_commit != PIN:
        raise ValueError("requires the pinned Retail artifact")
    if git(Path(tau2.__file__).resolve().parents[2], "rev-parse", "HEAD") != PIN:
        raise ValueError("pinned upstream checkout required")
    task, = [t for t in results.tasks if str(t.id) == ep.task_id]
    initial, actions, history = _initialization(task)
    env = get_environment()
    env.set_state(message_history=history, initialization_data=initial, initialization_actions=actions)
    messages = data["simulations"][index]["messages"]
    steps = ep.steps if step_id is None else ep.steps[:step_id + 1]
    if step_id is not None:
        pointer = steps[-1].source_pointer.split("/messages/")[1].split("/")
        i = int(pointer[0])
        end = next((k for k in range(i + 1, len(messages)) if messages[k]["role"] == "assistant"), len(messages))
        messages = messages[:end]
        if len(pointer) == 3:
            messages[i]["tool_calls"] = messages[i]["tool_calls"][:int(pointer[2]) + 1]
    checked = diagnose(messages, {"termination_reason": ep.termination_reason}, env)
    calls = iter(checked["tool_trace"])
    output = []
    for step in steps:
        entry = next(calls) if step.action == "tool" else {}
        row = {"episode_id": ep.episode_id, "step_id": step.step_id, "action_id": step.action_id,
               "status": entry.get("replay", "RECORDED_ONLY"), "source_sha256": ep.source_sha256,
               "source_pointer": step.source_pointer, "recorded_result_sha256": entry.get("observed_sha256"),
               "replayed_result_sha256": entry.get("replayed_sha256"),
               "replayed_state_changes": len(entry["state_changes"]) if entry.get("replay") in {"MATCH", "DIVERGED"} else None}
        output.append(row)
    return output if step_id is None else output[-1:]


def _source_worker(request):
    root = Path(__file__).resolve().parents[1]
    worker = subprocess.run([sys.executable, "-m", "research_infra.replay"], input=json.dumps(request),
                            encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            cwd=root, timeout=180, env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                                                       "PYTHONPATH": os.pathsep.join(map(str, (root, root / "benchmark_release"))),
                                                       "PYTHONIOENCODING": "utf-8"})
    if worker.returncode:
        raise ValueError("Local Retail replay worker failed before returning its result")
    reply = json.loads(worker.stdout)
    if "error" in reply:
        raise ValueError("Local Retail replay failed: " + reply["error"])
    return reply["rows"]


def replay_episodes(episodes, step_id=None, *, source_path=None):
    """Batch native GoalBench projections so one worker can replay the selected episodes."""
    rows = [validate_episode(e.model_dump()) for e in episodes]
    if rows and source_path is not None and all(e.benchmark == "goalbench-retail-v2" for e in rows):
        if step_id is not None and (type(step_id) is not int or any(not 0 <= step_id < len(e.steps) for e in rows)):
            raise ValueError("step_id out of range")
        path = Path(source_path).resolve()
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if any(e.source_sha256 != source_hash for e in rows):
            raise ValueError("historical replay source hash mismatch")
        return _source_worker({"episodes": [e.model_dump() for e in rows], "path": str(path), "step_id": step_id})
    return [row for e in rows for row in replay_episode(e, step_id, source_path=source_path)]


def replay_episode(episode: Episode, step_id: int | None = None, *, source_path: Path | None = None) -> list[dict]:
    """Reconstruct from the initial state. A single-step replay executes its prefix."""
    ep = validate_episode(episode.model_dump())
    if step_id is not None and (type(step_id) is not int or not 0 <= step_id < len(ep.steps)):
        raise ValueError("step_id out of range")
    if source_path is not None:
        if ep.benchmark == "goalbench-retail-v2":
            return replay_episodes([ep], step_id, source_path=source_path)
        if ep.benchmark != "tau2-retail":
            raise ValueError("source_path is supported only for the tau2-retail adapter")
        path = Path(source_path).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest().upper() != (ep.source_sha256 or "").upper():
            raise ValueError("historical replay source hash mismatch")
        # Some upstream tools emit full database objects on stderr. Isolate
        # their process and discard its diagnostic streams, including on error.
        return _source_worker({"episode": ep.model_dump(), "path": str(path), "step_id": step_id})
    rows = []
    env = None
    sft = ep.benchmark == "sft-counter-v1"
    # The SFT recorder emits exactly one decision. Rejections have no tool
    # receipt; their recorded final state should still equal the initial state.
    rejected = sft and ep.termination_reason in {
        "MISSING_EOS", "INVALID_ENCODING", "BUDGET_EXCEEDED", "INVALID_COMMAND", "WRONG_TOOL", "INVALID_ARGUMENTS",
    }
    completed_call = sft and ep.termination_reason in {"GOAL_REACHED", "GOAL_MISSED"}
    portable = (ep.benchmark == "mock-counter-v1" or rejected or completed_call) and ep.payload_policy == "counter-integers-v1"
    if sft and portable and len(ep.steps) != 1:
        raise ValueError("SFT counter v1 records exactly one decision")
    if portable and ep.steps:
        initial = (ep.steps[0].observation or {}).get("value")
        if not sft or initial is not None:
            env = CounterTools(initial)
    for step in ep.steps:
        differences = []
        record = {"episode_id": ep.episode_id, "step_id": step.step_id, "action_id": step.action_id,
                  "source_sha256": ep.source_sha256, "source_pointer": step.source_pointer,
                  "source_line": ep.source_line, "differences": differences, "recorded_step_success": step.step_success}
        if sft:
            record.update(termination_reason=ep.termination_reason, tool_reexecuted=False)
        if env is None:
            record["status"] = "RECORDED_ONLY"
        else:
            record["prefix_matches"] = all(r["status"] == "MATCH" for r in rows)
            try:
                if not rejected and step.tool_arguments is None:
                    raise ValueError("missing tool arguments")
                _recursive_diff({"value": env.value}, {"value": (step.observation or {}).get("value")},
                                path="before", output=differences)
                if rejected:
                    actual = None
                    _recursive_diff(None, step.tool_arguments, path="tool_arguments", output=differences)
                else:
                    if completed_call and not (step.tool_name == "add" and step.arguments_valid is True
                                              and CounterTools.accepts(step.tool_name, step.tool_arguments)
                                              and step.tool_arguments["delta"] in SFT_COUNTER_COMMANDS.values()):
                        raise ValueError("invalid recorded SFT counter call")
                    actual = env.call(step.tool_name, step.tool_arguments)
                    if sft:
                        record["tool_reexecuted"] = True
                _recursive_diff(actual, step.tool_result, path="tool_result", output=differences)
                _recursive_diff({"value": env.value}, step.environment_state, path="environment_state", output=differences)
                record["status"] = "NOT_EXECUTED" if rejected else "MATCH"
                if differences:
                    record["status"] = "MISMATCH"
            except ValueError as exc:
                record.update(status="EXECUTION_ERROR", error=str(exc))
        rows.append(record)
        if step_id == step.step_id:
            return [record]
    return rows


if __name__ == "__main__":
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        try:
            if "episodes" in request:
                from .goalbench_trajectory import replay_archive
                rows = replay_archive(request["episodes"], Path(request["path"]), request["step_id"])
            else:
                rows = _retail_replay(validate_episode(request["episode"]), Path(request["path"]), request["step_id"])
            response = {"rows": rows}
        except Exception as exc:
            # Do not echo an upstream exception containing tool inputs or state.
            response = {"error": type(exc).__name__}
    print(json.dumps(response, allow_nan=False))
