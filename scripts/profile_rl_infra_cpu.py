"""Offline Retail profiling/parity smoke. Never loads a policy model or calls an API."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

from src.rl.profiling import profile_session, profiling_sources, span
from src.rl.retail_agentic_env import RetailAgenticEnvironment


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_episode(delay_seconds):
    from tau2.data_model.message import AssistantMessage
    from tau2.user.user_simulator import UserSimulator
    from tau2.user.user_simulator_base import STOP, UserState

    def factory(environment, task, messages, seed):
        user = UserSimulator.__new__(UserSimulator)
        user.llm, user.llm_args, user.tools = "offline-scripted", {}, []
        return user, UserState(messages=deepcopy(messages), system_messages=[])

    def response(**kwargs):
        if delay_seconds:
            time.sleep(delay_seconds)
        return AssistantMessage(role="assistant", content=STOP, cost=0.)

    with patch("tau2.user.user_simulator.generate", side_effect=response):
        env = RetailAgenticEnvironment(user_factory=factory)
        env.reset(task_id="1", initial_user_message="Offline profiling probe", user_seed=7)
        observation = env.list_all_product_types()
        env.respond_to_user("This is a deterministic CPU probe.")
        reward = env.get_reward()  # Real programmatic evaluator/replay, no LLM judge.
    behavior = {"observation": observation, "reward": reward,
                "reward_details": env._last_reward_info,
                "messages": [(m.role, m.content) for m in env._messages],
                "final_db": env._environment.tools.db.model_dump()}
    return hashlib.sha256(json.dumps(behavior, sort_keys=True, default=str).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mock-user-delay-ms", type=float, default=0.)
    args = parser.parse_args()
    if min(args.episodes, args.repeats) < 1 or args.mock_user_delay_ms < 0:
        parser.error("positive episodes/repeats and nonnegative delay required")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    # Freeze an explicit offline configuration; inherited training settings must
    # not activate semantic/API rewards or write into an existing run's logs.
    from src.rl.retail_agentic_env import DEFAULT_REWARD_CONFIG
    settings = {"POLICYAGENT_REWARD_CONFIG_JSON": json.dumps(DEFAULT_REWARD_CONFIG),
                "POLICYAGENT_REQUIRE_TRANSPORT_COMPLETE_GROUPS": "0",
                "POLICYAGENT_ROLLOUT_STAGE": "FULL_TASK",
                "POLICYAGENT_MAX_CUSTOMER_TURNS": "8", "POLICYAGENT_MAX_TOOL_CALLS": "24",
                "POLICYAGENT_TOOL_ITERATION_LIMIT_AS_TERMINAL_FAILURE": "0",
                "POLICYAGENT_COMPLETION_BUDGET_AS_TERMINAL_FAILURE": "0",
                "POLICYAGENT_ROLLOUT_LOG": "", "POLICYAGENT_ROLLOUT_EVIDENCE_LOG": "",
                "POLICYAGENT_SYSTEM_FAILURE_LOG": ""}
    records = []
    manifest = {"scope": "CPU_SCRIPTED_USER_REAL_RETAIL_NOT_MODEL_BENCHMARK",
                "command": [sys.executable, *sys.argv], "python": sys.version,
                "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "sources_sha256": profiling_sources(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "episodes_per_arm": args.episodes, "repeats": args.repeats,
                "mock_user_delay_ms": args.mock_user_delay_ms, "task_ids": ["1"],
                "user_seed": 7, "policy_model": None, "training": False,
                "external_api_called": False, "gpu_used": False,
                "reward_config": DEFAULT_REWARD_CONFIG}
    manifest["execution_settings"] = settings
    upstream = os.environ.get("POLICYAGENT_TAU2_ROOT", "D:/tau2-bench")
    manifest["upstream_commit"] = subprocess.check_output(
        ["git", "-c", f"safe.directory={Path(upstream).as_posix()}", "-C", upstream,
         "rev-parse", "HEAD"], text=True).strip()
    save(args.output_dir / "manifest.json", manifest)
    with patch.dict(os.environ, settings), patch.object(
            socket.socket, "connect", side_effect=AssertionError("Network prohibited in CPU probe")):
        # Imports/environment warmup excluded; both arms use the same process.
        expected = run_episode(0.)
        for repeat in range(args.repeats):
            for enabled in ([False, True] if repeat % 2 == 0 else [True, False]):
                directory = args.output_dir / f"repeat_{repeat}_{'on' if enabled else 'off'}"
                directory.mkdir()
                clock_start = time.perf_counter()
                with profile_session(directory) if enabled else nullcontext():
                    with span("cpu_probe_batch"):
                        digests = [run_episode(args.mock_user_delay_ms / 1000)
                                   for _ in range(args.episodes)]
                record = {"repeat": repeat, "profiling": enabled,
                          "elapsed_seconds_including_profile_flush": time.perf_counter() - clock_start,
                          "behavior_hashes": digests, "behavior_matches_warmup": all(h == expected for h in digests)}
                records.append(record)
                save(directory / "result.json", record)
    pairs = []
    for repeat in range(args.repeats):
        off = next(r for r in records if r["repeat"] == repeat and not r["profiling"])
        on = next(r for r in records if r["repeat"] == repeat and r["profiling"])
        pairs.append(on["elapsed_seconds_including_profile_flush"] /
                     off["elapsed_seconds_including_profile_flush"] - 1)
    summary = {"scope": manifest["scope"], "records": records,
               "behavior_parity": all(r["behavior_matches_warmup"] for r in records),
               "paired_wall_overhead_ratios": pairs,
               "median_paired_wall_overhead_ratio": statistics.median(pairs),
               "limits": ["No policy inference/backward", "Mock user latency is not API latency",
                          "Small CPU sample; no GPU or asynchronous speedup conclusion"]}
    save(args.output_dir / "summary.json", summary)
    if not summary["behavior_parity"]:
        raise RuntimeError("Profiling changed deterministic behavior")
    print(json.dumps({"output": str(args.output_dir), "parity": True,
                      "median_overhead_ratio": summary["median_paired_wall_overhead_ratio"]}))


if __name__ == "__main__":
    main()
