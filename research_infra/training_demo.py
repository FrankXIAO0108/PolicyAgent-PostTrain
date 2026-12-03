"""Bridge a real offline mini-agent-rl scalar-policy rollout to aligned research signals."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys

from contracts.json_io import canonical_json_sha256
from .credit import assign_advantage, assign_credit, from_mini_trajectory
from .tracker import read_json, save_json, sha256, source_binding
from .training import GRPO, Rollout, evaluate_objective


ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "mini-agent-rl"


def run_training_demo(output_dir: Path, *, seed: int = 0):
    """Expose the separate mini project to the worker only; never modify parent sys.path."""
    output_dir = Path(output_dir).resolve()
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected nonnegative integer seed")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (ROOT, MINI)))}
    subprocess.run([sys.executable, "-m", "research_infra.training_demo", "--worker", "--output",
                    str(output_dir), "--seed", str(seed)], cwd=ROOT, env=env, check=True, timeout=60)
    return read_json(output_dir / "summary.json")


def _worker(out, seed):
    from mini_agent_rl.contracts import PolicySnapshot, Task, canonical
    from mini_agent_rl.controller import source_hashes
    from mini_agent_rl.environments.arithmetic import ArithmeticEnvironment
    from mini_agent_rl.learner import ToyGRPOLearner
    from mini_agent_rl.observability import Events
    from mini_agent_rl.policies.toy import ToyPolicy, logprob
    from mini_agent_rl.rollout import RolloutWorker

    out.mkdir(parents=True, exist_ok=False)
    config = read_json(MINI / "configs" / "toy.json")
    config.update(seed=seed, updates=1)
    task = Task("arithmetic", seed, "lookup, add, submit")
    snapshot = PolicySnapshot(0, "toy_scalar", canonical({"logit": config["initial_logit"]}))
    policy = ToyPolicy(snapshot)
    seeds = [seed + i + 1 for i in range(config["group_size"])]
    worker = RolloutWorker(ArithmeticEnvironment, Events(out / "events.jsonl"), config["max_steps"],
                           config["max_completion_tokens"])
    group = worker.collect_group(task, policy, "g0", seeds)
    group.validate(len(seeds), snapshot)
    save_json(out / "raw_group.json", asdict(group))
    versions = source_hashes()
    vocab = canonical_json_sha256([versions["environments/arithmetic.py"], versions["policies/toy.py"]])
    env = ArithmeticEnvironment()
    initial = env.reset(task).observation_ids
    env.close()
    rows = []
    for trajectory in group.trajectories:
        tokens = []
        for t in from_mini_trajectory(trajectory):
            if t.mask:
                current = logprob(t.token_id, policy.logit)
                if current != t.old_logprob:
                    raise ValueError("Toy scorer disagrees with the recorded sampling probability")
                t = replace(t, logprob=current, reference_logprob=logprob(t.token_id, config["initial_logit"]),
                            sources={**t.sources, "logprob": "mini_agent_rl.policies.toy.logprob(current)",
                                     "reference_logprob": "mini_agent_rl.policies.toy.logprob(frozen initial)"},
                            score_models={**t.score_models, "logprob": snapshot.sha256,
                                          "reference_logprob": snapshot.sha256},
                            tokenizer_sha256=vocab, prefix_sha256=canonical_json_sha256(
                                [*initial, *(p.token_id for p in tokens)]))
            tokens.append(t)
        rows.append(Rollout(task.task_id, canonical_json_sha256(asdict(task)), snapshot.sha256, tuple(tokens),
                            trajectory.reward, seed, initial, vocab, group.group_id))
    objective = evaluate_objective(GRPO(tuple(rows), len(rows), seed, config["clip_epsilon"], config["beta"]))
    exported, diagnostics = [], []
    for row in rows:
        tokens = assign_credit(row.tokens, mode="episode", values={row.id: row.reward}, origin="arithmetic terminal")
        tokens = assign_advantage(tokens, mode="outcome", group_advantage=objective["advantages"][row.id],
                                  origin="g0 group-relative scalar reward")
        # The native scalar learner reports the group update, not per-token losses.
        for t in tokens:
            exported.append(t.to_dict())
            if t.mask:
                diagnostics.append({"episode_id": t.episode_id, "token_position": t.token_position,
                                    "token_id": t.token_id, "diagnostic_sft_nll": -t.logprob})
    save_json(out / "tokens.json", exported)
    save_json(out / "token_diagnostics.json", {
        "schema_version": "token-nll-diagnostic-v1", "source": "tokens.json/logprob",
        "source_sha256": sha256(out / "tokens.json"), "rule": "negative LM logprob on action tokens",
        "used_for_update": False, "measurements": diagnostics,
    })
    native = ToyGRPOLearner(config, snapshot=snapshot).update(group)
    save_json(out / "config.json", dict(config=config, task=asdict(task), candidate_seeds=seeds,
                                        scalar_snapshot=asdict(snapshot), codec="arithmetic symbolic token IDs"))
    report = dict(schema_version="research-scalar-bridge-v2", scope="offline synthetic scalar Bernoulli",
                  candidate_count=len(rows), action_tokens=sum(t["mask"] for t in exported),
                  observation_tokens=sum(not t["mask"] for t in exported), rewards=[r.reward for r in rows],
                  research_objective=objective, mini_scalar_sgd_update=native, cost_usd=0., external_calls=0,
                  token_loss_kind="unmeasured per-token GRPO loss; SFT NLL in token_diagnostics.json",
                  research_sources=source_binding(), mini_sources=versions,
                  artifacts={name: sha256(out / name) for name in (
                      "config.json", "raw_group.json", "tokens.json", "token_diagnostics.json", "events.jsonl")})
    save_json(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _worker(args.output, args.seed)
    else:
        result = run_training_demo(args.output, seed=args.seed)
        print(json.dumps({k: result[k] for k in ("scope", "candidate_count", "action_tokens", "rewards")}))


if __name__ == "__main__":
    main()
