"""Train the same CPU PPO student with configurable, evidence-bound reward recipes."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

from contracts.provenance import ROOT, digest
from . import sft_lm as lm
from ._artifact_io import write_new
from .analysis import compare
from .counter_sources import bind_counter_sources
from .ppo_cpu import score_ppo_reward
from .preference_study import _condition
from .replay import CounterTools
from .rewards import reward_summary
from .sft_counter import _execute, make_corpus
from .sft_mixture import _source_snapshot
from .studies import run_study
from .tracker import read_json, save_json, sha256 as file_sha256, source_binding


DEFAULT_CONFIG = ROOT / "configs/research_ppo_reward_v1.json"


def _inputs(cfg):
    fields = {"schema_version", "source_study", "source_comparison_sha256", "student_variant", "seeds",
              "rollout_initials", "eval_initials", "max_new_tokens", "learning_rate", "ppo", "recipes"}
    if set(cfg) != fields or cfg["schema_version"] != "counter-ppo-reward-study-v1":
        raise ValueError("Expected a counter-ppo-reward-study-v1 configuration")
    ppo = cfg["ppo"]
    if set(ppo) != {"rounds", "batch_size", "samples_per_prompt", "update_epochs", "temperature", "clip", "value_coefficient"}:
        raise ValueError("Incomplete PPO recipe")
    if any(type(n) is not int or n < 1 for n in (cfg["max_new_tokens"], ppo["rounds"], ppo["batch_size"],
                                                  ppo["samples_per_prompt"], ppo["update_epochs"])):
        raise ValueError("Positive rollout and optimizer budgets required")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (
            ppo["temperature"], ppo["clip"], ppo["value_coefficient"], cfg["learning_rate"])) or ppo["clip"] >= 1:
        raise ValueError("Invalid PPO optimizer or sampling parameter")
    seeds = cfg["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Distinct nonnegative integer seeds required")
    recipes = cfg["recipes"]
    if not isinstance(recipes, dict) or len(recipes) < 2:
        raise ValueError("Provide at least two named reward recipes")
    # Fail before opening the study if the specified score lacks counter evidence.
    hashes = set()
    for recipe in recipes.values():
        for text in ("add +1", "add -1", None):
            step, _, success = _execute(CounterTools(0), 1, text, text is not None, over_budget=False)
            score = score_ppo_reward("preflight", "preflight", success, step.model_dump(), recipe)
        hashes.add(score["reward_config_sha256"])
    if len(hashes) != len(recipes):
        raise ValueError("Use distinct reward recipes")
    corpus, evaluation = make_corpus(cfg["rollout_initials"], cfg["eval_initials"])
    tasks = [{k: row[k] for k in ("task_id", "input", "split", "metadata")}
             for pair in zip(corpus["up@v1"], corpus["down@v1"], strict=True) for row in pair]
    if ppo["batch_size"] > len(tasks):
        raise ValueError("PPO batch exceeds the number of prompts")
    return tasks, evaluation


def _audit_updates(updates, recipe):
    scores, counts = [], Counter()
    for step in updates:
        for row in step["rollouts"]:
            text, ended = lm.decode_generated(row["generated_ids"])
            env = CounterTools(row["initial"])
            action, stop, success = _execute(env, row["goal"], text, ended, over_budget=False)
            action.timestamp = row["step"]["timestamp"]
            if (action.model_dump() != row["step"] or env.value != row["final_state"] or row["task_success"] is not success
                    or row["termination_reason"] != stop):
                raise ValueError("Recorded action or outcome differs from the emitted token sequence")
            score = score_ppo_reward(row["episode_id"], row["task_id"], success, row["step"], recipe,
                                     experiment_id=row["experiment_id"])
            reward = score["training_reward"]
            n = len(row["generated_ids"])
            if (row["reward_evidence"] != score or row["reward"] != reward
                    or row["returns"] != [reward] * n or row["token_rewards"] != [0.] * (n - 1) + [reward]
                    or len(row["old_values"]) != n or row["advantages"] != [reward - v for v in row["old_values"]]):
                raise ValueError("Reward evidence, return or advantage does not match the configured score")
            counts[stop] += 1
            scores.append(score)
    return {"summary": reward_summary(scores), "termination_counts": dict(counts),
            "training_reward_histogram": dict(Counter(str(s["training_reward"]) for s in scores))}


def run_reward_study(config_path, output, *, command, source_study=None):
    config_path, output = Path(config_path), Path(output)
    if output.exists():
        raise FileExistsError(output)
    raw = config_path.read_bytes()
    cfg = json.loads(raw)
    tasks, evaluation = _inputs(cfg)
    root = Path(source_study).resolve() if source_study else (config_path.resolve().parent / cfg["source_study"]).resolve()
    models = bind_counter_sources(root, cfg, {"student": cfg["student_variant"]}, tasks, evaluation)
    settings = {"dataset": {"train_tasks": tasks, "eval_initials": cfg["eval_initials"], "held_out_sha256": digest(evaluation),
                            "source_comparison_sha256": cfg["source_comparison_sha256"]},
                "model": {"device": "cpu", "student_by_seed": models, "architecture": "GPT2LMHeadModel"},
                "prompt": {"generator": "counter-sft-v1", "codec": lm.CODEC},
                "training": {"method": "ppo", "optimizer": "AdamW", "learning_rate": cfg["learning_rate"], **cfg["ppo"]},
                "sampling": {"decoder": "fresh temperature-scaled categorical", "max_new_tokens": cfg["max_new_tokens"]},
                "evaluation": {"decode": "unconstrained greedy", "oracle": "counter final state"},
                "reward": {"recipe": {}, "scale": "signed-unit-v1"},
                "environment": "in_memory_counter", "tools": ["add"], "task_ids": [r["task_id"] for r in evaluation]}
    design = {"study": "Counter PPO training reward", "kind": "reward",
              "hypothesis": "Adding execution feedback changes the training signal on valid wrong-direction actions.",
              "settings": settings, "seeds": cfg["seeds"], "factors": ["reward.recipe"],
              "variants": {k: {"reward.recipe": recipe} for k, recipe in cfg["recipes"].items()}}
    binding = source_binding()
    snapshot = _source_snapshot(binding["source_sha256"])
    binding.update(packages={p: version(p) for p in ("torch", "transformers", "safetensors")},
                   study_config_sha256=sha256(raw).hexdigest(), source_archive_sha256=sha256(snapshot).hexdigest())

    def workload(config, directory):
        if config["variant"] == next(iter(cfg["recipes"])) and config["seed"] == cfg["seeds"][0]:
            write_new(output / "source_snapshot.tar.gz", snapshot)
            write_new(output / "input_config.json", raw)
        seed, recipe = config["seed"], config["settings"]["reward"]["recipe"]
        params = {**cfg, "ppo": {**cfg["ppo"], "reward_config": recipe, "experiment_id": directory.name}}
        result = _condition(directory, seed, "ppo", models[str(seed)]["student"], root, params, None, tasks, evaluation)
        updates = [json.loads(line) for line in (directory / "updates.jsonl").read_bytes().splitlines()]
        audit = _audit_updates(updates, recipe)
        save_json(directory / "reward_summary.json", audit)
        result["artifacts"].append("reward_summary.json")
        return result

    with lm.cpu_session():
        return run_study(output, design, workload, command=command, binding=binding)


def verify_study(output):
    root = Path(output)
    original = read_json(root / "report/comparison.json")
    report = compare(root / "runs", [r["run_id"] for r in original["runs"]])
    if report != original or report["design"]["factors"] != ["reward.recipe"]:
        raise ValueError("Incorrect paired reward comparison")
    code = report["design"]["source"]
    if (file_sha256(root / "input_config.json") != code["study_config_sha256"] or
            file_sha256(root / "source_snapshot.tar.gz") != code["source_archive_sha256"]):
        raise ValueError("Shared reward-study source or config digest mismatch")
    cfg = read_json(root / "input_config.json")
    if set(cfg["recipes"]) != set(report["levels"]):
        raise ValueError("Reported recipes differ from the frozen config")
    starts = {}
    for run in report["runs"]:
        directory = root / "runs" / run["run_id"]
        recipe = cfg["recipes"][run["variant"]]
        if recipe != report["levels"][run["variant"]]["reward.recipe"]:
            raise ValueError("Reward recipe differs from the frozen settings")
        rounds = [json.loads(line) for line in (directory / "updates.jsonl").read_bytes().splitlines()]
        if any(row["experiment_id"] != directory.name for step in rounds for row in step["rollouts"]):
            raise ValueError("Rollout belongs to another experiment")
        if _audit_updates(rounds, recipe) != read_json(directory / "reward_summary.json"):
            raise ValueError("Reward training records do not reproduce their summary")
        initial = (rounds[0]["actor_before_sha256"], rounds[0]["critic_before_sha256"],
                   [(row["task_id"], row["sampling_seed"], row["generated_ids"]) for row in rounds[0]["rollouts"]])
        if starts.setdefault(run["seed"], initial) != initial:
            raise ValueError("Paired recipes do not share their starting weights or first rollout batch")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-study", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    command = [sys.executable, "-m", "research_infra.ppo_reward_study", *(sys.argv[1:] if argv is None else argv)]
    if args.verify:
        report = verify_study(args.verify)
    else:
        report = run_reward_study(args.config, args.output, command=command, source_study=args.source_study)
    print(json.dumps({"runs": len(report["runs"]), "report": str((args.verify or args.output) / "report/comparison.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
