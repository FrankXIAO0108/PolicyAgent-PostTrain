"""Compare offline DPO, fresh on-policy PPO and the frozen starting student on the CPU."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

from contracts.json_io import canonical
from contracts.provenance import ROOT, digest
from . import sft_lm as lm
from ._artifact_io import write_new
from .analysis import compare
from .counter_sources import bind_counter_sources
from .dpo_cpu import prepare_pairs, run_dpo
from .evaluation import evaluate
from .ppo_cpu import critic_sha256, load_critic, new_critic, run_ppo, save_critic
from .sft_counter import make_corpus
from .sft_mixture import _evaluate, _source_snapshot
from .studies import run_study
from .tracker import read_json, save_json, sha256 as file_sha256, source_binding
from .trajectory import read_episodes


DEFAULT_CONFIG = ROOT / "configs/research_dpo_ppo_cpu_v1.json"
METHODS = ("frozen_student", "dpo", "ppo")


def _inputs(cfg):
    keys = {"schema_version", "source_study", "source_comparison_sha256", "pool_study", "pool_comparison_sha256",
            "seeds", "student_variant", "rollout_initials", "eval_initials", "max_new_tokens", "learning_rate", "dpo", "ppo"}
    if set(cfg) != keys or cfg["schema_version"] != "counter-dpo-ppo-study-v1":
        raise ValueError("Expected a counter-dpo-ppo-study-v1 configuration")
    dpo, ppo = cfg["dpo"], cfg["ppo"]
    if (set(dpo) != {"pair_budget", "batch_size", "epochs", "beta"} or set(ppo) !=
            {"rounds", "batch_size", "samples_per_prompt", "update_epochs", "temperature", "clip", "value_coefficient"}):
        raise ValueError("Incomplete training recipes")
    if any(type(v) is not int or v < 1 for v in (
        cfg["max_new_tokens"], dpo["pair_budget"], dpo["batch_size"], dpo["epochs"],
        ppo["rounds"], ppo["batch_size"], ppo["samples_per_prompt"], ppo["update_epochs"],
    )):
        raise ValueError("Expected positive integer budgets")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (
        cfg["learning_rate"], dpo["beta"], ppo["temperature"], ppo["clip"], ppo["value_coefficient"],
    )) or ppo["clip"] >= 1:
        raise ValueError("Invalid optimizer, temperature, clipping or value coefficient")
    if (dpo["pair_budget"] % dpo["batch_size"] or
            dpo["pair_budget"] // dpo["batch_size"] * dpo["epochs"] != ppo["rounds"] * ppo["update_epochs"]):
        raise ValueError("This paired study requires equal optimizer step budgets and complete DPO batches")
    seeds = cfg["seeds"]
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Specify distinct source seeds")
    corpus, evaluation = make_corpus(cfg["rollout_initials"], cfg["eval_initials"])
    tasks = [{k: row[k] for k in ("task_id", "input", "split", "metadata")}
             for pair in zip(corpus["up@v1"], corpus["down@v1"], strict=True) for row in pair]
    if ppo["batch_size"] > len(tasks):
        raise ValueError("PPO batch exceeds the prompt pool")
    return tasks, evaluation


def _prepare_offline(root, cfg, models, tasks):
    archive = (root / "training/report/comparison.json").read_bytes()
    if sha256(archive).hexdigest() != cfg["pool_comparison_sha256"]:
        raise ValueError("Offline pool comparison hash mismatch")
    controls = json.loads(archive)["design"]["controls"]
    dataset = controls["dataset"]
    if (dataset["source_comparison_sha256"] != cfg["source_comparison_sha256"]
            or set(cfg["eval_initials"]) & set(dataset["rollout_initials"] + dataset["eval_initials"])):
        raise ValueError("Candidate source mismatch or held-out states overlap the source RSFT study")
    prepared, bindings = {}, {}
    for seed in cfg["seeds"]:
        source = models[str(seed)]["student"]
        bound = dataset["pools"][str(seed)]
        if (bound["file"] != f"pools/seed-{seed}.jsonl" or bound["source_run_id"] != source["run_id"]
                or bound["source_weights_sha256"] != source["weights_sha256"]):
            raise ValueError("Offline pool belongs to a different student or seed")
        data = (root / bound["file"]).read_bytes()
        if sha256(data).hexdigest() != bound["sha256"]:
            raise ValueError("Offline candidate bytes differ from their frozen digest")
        groups = [json.loads(line) for line in data.splitlines()]
        by_task = {group["task_id"]: group for group in groups}
        if len(by_task) != len(groups) or not all(task["task_id"] in by_task for task in tasks):
            raise ValueError("Duplicate or missing offline training task")
        selected_groups = [by_task[task["task_id"]] for task in tasks]
        if any(g["source_seed"] != seed or g["model_sha256"] != source["weights_sha256"]
               or (g["input"], g["initial"], g["goal"]) != (t["input"], t["metadata"]["initial"], t["metadata"]["goal"])
               for g, t in zip(selected_groups, tasks, strict=True)):
            raise ValueError("Offline and online task conditions differ")
        selection = prepare_pairs(selected_groups, seed=seed, pair_budget=cfg["dpo"]["pair_budget"])
        if not selection["report"]["ready"]:
            raise ValueError(f"Insufficient distinct, execution-verified preference pairs for seed {seed}")
        prepared[seed] = selection
        bindings[str(seed)] = {"pool_file": bound["file"], "pool_sha256": bound["sha256"],
                               "examined_candidates": sum(len(g["candidates"]) for g in selected_groups),
                               "selection_sha256": digest(selection["pairs"])}
    return prepared, bindings


def _optimize(method, actor, checkpoint, directory, seed, selection, tasks, cfg):
    counts = {"optimizer_steps": 0, "fresh_rollouts": 0, "fresh_generated_tokens": 0, "preference_pairs": 0,
              "optimizer_response_token_exposures": 0}
    if method == "frozen_student":
        return counts, [], None
    critic = None
    artifacts = ["updates.jsonl"]
    with (directory / "updates.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        def record(event):
            stream.write(canonical(event) + "\n")
            stream.flush()

        if method == "dpo":
            recipe = cfg["dpo"]
            save_json(directory / "pairs.json", selection)
            artifacts.append("pairs.json")
            reference = lm.load_checkpoint(checkpoint)
            steps = run_dpo(actor, reference, selection, beta=recipe["beta"], learning_rate=cfg["learning_rate"],
                            batch_size=recipe["batch_size"], epochs=recipe["epochs"], update_student=True,
                            on_step=record)
            counts.update(optimizer_steps=len(steps), preference_pairs=len(selection["pairs"]),
                          optimizer_response_token_exposures=sum(s["token_count"] for s in steps))
        elif method == "ppo":
            recipe = cfg["ppo"]
            critic = new_critic(actor)
            rounds = run_ppo(actor, critic, tasks, seed=seed, learning_rate=cfg["learning_rate"], **recipe,
                             max_new_tokens=cfg["max_new_tokens"], update=True, on_round=record)
            tokens = sum(r["sampled_tokens"] for r in rounds)
            counts.update(optimizer_steps=sum(r["optimizer_steps"] for r in rounds),
                          fresh_rollouts=sum(len(r["rollouts"]) for r in rounds), fresh_generated_tokens=tokens,
                          optimizer_response_token_exposures=sum(r["sampled_tokens"] * len(r["epochs"]) for r in rounds))
        else:
            raise ValueError("Unknown training method")
    expected_steps = cfg["ppo"]["rounds"] * cfg["ppo"]["update_epochs"]
    if counts["optimizer_steps"] != expected_steps or counts["optimizer_response_token_exposures"] < 1:
        raise ValueError("Incomplete optimizer budget")
    return counts, artifacts, critic


def _condition(directory, seed, method, source, root, cfg, selection, tasks, evaluation):
    checkpoint = root / "runs" / source["run_id"] / "checkpoint"
    actor = lm.load_checkpoint(checkpoint)
    initial = lm.weights_sha256(actor)
    if initial != source["weights_sha256"]:
        raise ValueError("Wrong initial policy")
    before = _evaluate(actor, evaluation, directory, "before", initial, cfg["max_new_tokens"])
    counts, artifacts, critic = _optimize(method, actor, checkpoint, directory, seed, selection, tasks, cfg)
    final = lm.weights_sha256(actor)
    if method == "frozen_student":
        if initial != final:
            raise ValueError("Frozen policy changed")
    else:
        checkpoint = directory / "checkpoint"
        lm.save_checkpoint(actor, checkpoint)
        artifacts.extend(p.relative_to(directory).as_posix() for p in sorted(checkpoint.iterdir()) if p.is_file())
    loaded = lm.load_checkpoint(checkpoint)
    if lm.weights_sha256(loaded) != final:
        raise ValueError("Reloaded actor differs from the final policy")
    value_hash = None
    if critic is not None:
        critic_path = directory / "critic.safetensors"
        save_critic(critic, critic_path, actor_sha256=final)
        value_hash = critic_sha256(critic)
        if critic_sha256(load_critic(loaded, critic_path)) != value_hash:
            raise ValueError("Reloaded critic differs from the final value head")
        artifacts.append(critic_path.name)
    after = _evaluate(loaded, evaluation, directory, "after", final, cfg["max_new_tokens"])
    save_json(directory / "training.json", {"method": method, "initial_actor_sha256": initial, "final_actor_sha256": final,
                                           "source_student": source, "final_critic_sha256": value_hash, "consumption": counts})
    metrics = {f"{stage}.{k}": v for stage, scores in (("before", before), ("after", after)) for k, v in scores.items()}
    return {"metrics": {**metrics, **counts}, "artifacts": artifacts + [
        "training.json", "before.json", "before.jsonl", "after.json", "after.jsonl"], "cost_usd": 0.0}


def run_comparison(config_path, output, *, command, source_study=None, pool_study=None):
    config_path, output = Path(config_path), Path(output)
    if output.exists():
        raise FileExistsError(output)
    raw = config_path.read_bytes()
    cfg = json.loads(raw)
    tasks, evaluation = _inputs(cfg)
    root = Path(source_study).resolve() if source_study else (config_path.resolve().parent / cfg["source_study"]).resolve()
    pool = Path(pool_study).resolve() if pool_study else (config_path.resolve().parent / cfg["pool_study"]).resolve()
    models = bind_counter_sources(root, cfg, {"student": cfg["student_variant"]}, tasks, evaluation)
    selections, pools = _prepare_offline(pool, cfg, models, tasks)
    settings = {"model": {"device": "cpu", "student_by_seed": models, "architecture": "GPT2LMHeadModel"},
                "dataset": {"offline_pools": pools, "pool_comparison_sha256": cfg["pool_comparison_sha256"],
                            "source_comparison_sha256": cfg["source_comparison_sha256"], "train_tasks": tasks,
                            "eval_initials": cfg["eval_initials"], "held_out_sha256": digest(evaluation)},
                "prompt": {"generator": "counter-sft-v1", "codec": lm.CODEC},
                "training": {"method": METHODS[0], "dpo": cfg["dpo"], "ppo": cfg["ppo"], "optimizer": "AdamW",
                             "learning_rate": cfg["learning_rate"], "weight_decay": 0},
                "sampling": {"dpo": "archived pairs", "ppo": "fresh temperature-scaled categorical sequences",
                             "max_new_tokens": cfg["max_new_tokens"]},
                "reward": "counter execution; DPO confirmed opposite outcomes; PPO terminal +1/-1",
                "evaluation": {"decode": "unconstrained greedy", "oracle": "final counter value",
                               "max_new_tokens": cfg["max_new_tokens"]},
                "environment": "in_memory_counter", "tools": ["add"], "task_ids": [r["task_id"] for r in evaluation]}
    design = {"study": "CPU DPO and PPO from a common counter student", "kind": "training_algorithm",
              "hypothesis": "Each training recipe can change instruction-conditioned tool execution from a common policy.",
              "settings": settings, "seeds": cfg["seeds"], "factors": ["training.method"],
              "variants": {m: {"training.method": m} for m in METHODS}}
    code = source_binding()
    snapshot = _source_snapshot(code["source_sha256"])
    code.update(packages={p: version(p) for p in ("torch", "transformers", "safetensors")},
                source_archive_sha256=sha256(snapshot).hexdigest(), study_config_sha256=sha256(raw).hexdigest())

    def workload(config, directory):
        method, seed = config["settings"]["training"]["method"], config["seed"]
        if method == METHODS[0] and seed == cfg["seeds"][0]:
            write_new(output / "input_config.json", raw)
            write_new(output / "source_snapshot.tar.gz", snapshot)
        return _condition(directory, seed, method, models[str(seed)]["student"], root, cfg, selections[seed], tasks, evaluation)

    with lm.cpu_session():
        return run_study(output, design, workload, command=command, binding=code)


def verify_study(output):
    """Rebuild paired results and evaluation aggregates from saved artifacts, without training."""
    output = Path(output)
    archived = read_json(output / "report/comparison.json")
    report = compare(output / "runs", [r["run_id"] for r in archived["runs"]])
    if report != archived or set(report["levels"]) != set(METHODS):
        raise ValueError("Report differs from the three verified run conditions")
    source, controls = report["design"]["source"], report["design"]["controls"]
    cfg = read_json(output / "input_config.json")
    if (source["study_config_sha256"] != file_sha256(output / "input_config.json") or
            source["source_archive_sha256"] != file_sha256(output / "source_snapshot.tar.gz")):
        raise ValueError("Configuration or source archive hash mismatch")
    if {(r["seed"], r["variant"]) for r in report["runs"]} != {(s, m) for s in cfg["seeds"] for m in METHODS}:
        raise ValueError("Missing configured seed or training condition")
    for run in report["runs"]:
        path = output / "runs" / run["run_id"]
        expected_initial = controls["model"]["student_by_seed"][str(run["seed"])]["student"]["weights_sha256"]
        training = read_json(path / "training.json")
        if training["initial_actor_sha256"] != expected_initial or training["method"] != run["variant"]:
            raise ValueError("Incorrect student or training method binding")
        for stage, weight in (("before", expected_initial), ("after", training["final_actor_sha256"])):
            record = read_json(path / f"{stage}.json")
            episodes = read_episodes(path / f"{stage}.jsonl")
            if (record["model_sha256"] != weight or [e.task_id for e in episodes] != controls["task_ids"]
                    or evaluate(episodes) != record["metric_details"] or
                    any(record["metrics"][k] != v["value"] for k, v in record["metric_details"].items()) or
                    any(run["values"][f"{stage}.{k}"] != v for k, v in record["metrics"].items())):
                raise ValueError("Evaluation evidence differs from reported metrics")
        if run["variant"] == "dpo":
            pairs = read_json(path / "pairs.json")["pairs"]
            if digest(pairs) != controls["dataset"]["offline_pools"][str(run["seed"])]["selection_sha256"]:
                raise ValueError("DPO pairs differ from the study design")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-study", type=Path, help="relocated frozen SFT checkpoint archive")
    parser.add_argument("--pool-study", type=Path, help="relocated frozen RSFT pool archive")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="run a study in a new directory")
    mode.add_argument("--verify", type=Path, help="check an existing archive without training")
    args = parser.parse_args(argv)
    command = [sys.executable, "-m", "research_infra.preference_study", *(sys.argv[1:] if argv is None else argv)]
    folder = args.verify or args.output
    report = verify_study(folder) if args.verify else run_comparison(
        args.config, folder, command=command, source_study=args.source_study, pool_study=args.pool_study)
    print(json.dumps({"runs": len(report["runs"]), "report": str(folder / "report/comparison.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
