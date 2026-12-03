"""Execute a controlled matrix using an explicitly supplied research workload."""
from copy import deepcopy
import inspect
from pathlib import Path

from contracts.provenance import digest
from .analysis import compare, export_table
from .rewards import reward_summary, score_episode
from .tracker import Run, field, save_json, sha256, source_binding, validate_config
from .trajectory import read_episodes, write_episodes


def run_study(output, design, runner, *, command, binding=None, upstream_commit=None):
    """runner(config, fresh_run_dir) returns metrics, relative artifacts and cost_usd.

    Record custom runner/model/environment source digests through binding for
    workloads outside the repository. Variant overrides must cover exactly the
    declared factors. All other settings are shared deep copies.
    """
    if set(design) != {"study", "kind", "hypothesis", "factors", "settings", "seeds", "variants"}:
        raise ValueError("Incomplete study design")
    seeds = design["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(type(s) is int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Distinct integer seeds required")
    if not isinstance(design["variants"], dict) or not design["variants"]:
        raise ValueError("Define at least one variant")
    configs, levels = [], set()
    for variant, changes in design["variants"].items():
        if set(changes) != set(design["factors"]) or digest(changes) in levels:
            raise ValueError("Variants require distinct values for the exact declared factors")
        levels.add(digest(changes))
        settings = deepcopy(design["settings"])
        for path, value in changes.items():
            field(settings, path)
            parent, _, key = path.rpartition(".")
            (field(settings, parent) if parent else settings)[key] = deepcopy(value)
        for seed in seeds:
            config = {k: deepcopy(design[k]) for k in ("study", "kind", "hypothesis", "factors")}
            config.update(seed=seed, variant=variant, settings=deepcopy(settings))
            validate_config(config)
            configs.append(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "design.json", design)
    binding = source_binding() if binding is None else deepcopy(binding)
    runner_source = inspect.getsourcefile(runner)
    if runner_source is None or not Path(runner_source).is_file():
        raise ValueError("A study workload needs an inspectable source file")
    binding["workload"] = {"callable": f"{runner.__module__}.{runner.__qualname__}",
                           "source_sha256": sha256(Path(runner_source))}
    ids = []
    for config in configs:
        with Run(output / "runs", config, command=command, binding=binding, upstream_commit=upstream_commit) as run:
            result = runner(deepcopy(config), run.path)
            run.finish(**result)
            ids.append(run.run_id)
    report = compare(output / "runs", ids)
    export_table(report, output / "report")
    return report


def rescore_study(trajectory_path, output, weights, *, command):
    """Change only weights on a frozen episode set; original measurements stay in JSONL."""
    path = Path(trajectory_path).resolve()
    before = sha256(path)
    episodes = read_episodes(path)
    if before != sha256(path) or not episodes:
        raise ValueError("Expected a nonempty stable episode set")
    design = dict(study="Offline reward ablation", kind="reward",
                  hypothesis="Reward composition changes the training signal on identical recorded actions.",
                  factors=["reward.weights"], seeds=[0],
                  variants={v: {"reward.weights": w} for v, w in weights.items()},
                  settings={"dataset": {"source_file": path.name, "sha256": before},
                            "model": sorted({e.model_name for e in episodes}), "prompt": "as-recorded",
                            "environment": sorted({e.benchmark for e in episodes}),
                            "tools": "as-recorded", "sampling": "no-resampling",
                            "training": "offline-signal-only", "evaluation": "frozen-episode-binary-success",
                            "task_ids": list(dict.fromkeys(e.task_id for e in episodes)),
                            "reward": {"version": "research-reward-v1", "weights": {}, "step_budget": 2}})

    def score(config, directory):
        write_episodes(directory / "episodes.jsonl", episodes)
        replayed = read_episodes(directory / "episodes.jsonl")
        inputs = config["settings"]["reward"]
        scores = [score_episode(ep, inputs["weights"], step_budget=inputs["step_budget"]) for ep in replayed]
        summary = reward_summary(scores)
        save_json(directory / "rewards.json", {"scores": scores, "summary": summary})
        return {"metrics": {"mean_reward": summary["mean"], "episodes_scored": summary["scored"],
                            "variance": summary["population_variance"], "reward_success_r": summary["pearson_with_task_success"]},
                "artifacts": ["episodes.jsonl", "rewards.json"], "cost_usd": 0}

    return run_study(output, design, score, command=command)
