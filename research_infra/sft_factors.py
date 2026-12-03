"""Separate CPU studies of synthetic supervision accuracy and GPT-2 hidden width."""
import argparse
from copy import deepcopy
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
from .datasets import DatasetRegistry
from .replay import CounterTools
from .sft_counter import make_corpus, _execute
from .sft_mixture import _sample, _fit_and_evaluate, _source_snapshot
from .studies import run_study
from .tracker import read_json, save_json, sha256 as file_hash, source_binding


DEFAULT_CONFIG = ROOT / "configs/research_sft_factors_v1.json"
FACTORS = {"data_quality": "dataset.flipped_initials", "model_size": "model.width"}


def _prepare(cfg):
    fields = {"schema_version", "seeds", "train_initials", "eval_initials", "corrupt_initials",
              "model", "alternative_width", "training", "max_new_tokens"}
    if set(cfg) != fields or cfg["schema_version"] != "counter-sft-factors-v1":
        raise ValueError("Expected a counter-sft-factors-v1 configuration")
    seeds = cfg["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Distinct integer seeds are required")
    corpus, held_out = make_corpus(cfg["train_initials"], cfg["eval_initials"])
    flipped = cfg["corrupt_initials"]
    if (not isinstance(flipped, list) or not flipped or any(type(i) is not int for i in flipped)
            or len(set(flipped)) != len(flipped) or not set(flipped) <= set(cfg["train_initials"])):
        raise ValueError("Only distinct training initial states can receive synthetic label errors")
    model, recipe = cfg["model"], cfg["training"]
    if set(model) != {"context_length", "width", "heads", "layers"} or set(recipe) != {"learning_rate", "epochs", "batch_size"}:
        raise ValueError("Expected the counter GPT-2 and AdamW recipe fields")
    alt = cfg["alternative_width"]
    if (any(type(v) is not int or v < 1 for v in (*model.values(), alt, cfg["max_new_tokens"], recipe["epochs"], recipe["batch_size"]))
            or alt <= model["width"] or any(w % model["heads"] for w in (alt, model["width"]))):
        raise ValueError("Positive dimensions, a larger alternative width and complete attention heads are required")
    if type(recipe["learning_rate"]) not in (int, float) or not math.isfinite(recipe["learning_rate"]) or recipe["learning_rate"] <= 0:
        raise ValueError("Expected a positive finite learning rate")
    size = 2 * len(cfg["train_initials"])
    if size % recipe["batch_size"]:
        raise ValueError("The full paired sample must divide into complete batches")
    lengths = {lm.token_counts(r) for rows in corpus.values() for r in rows}
    if len(lengths) != 1:
        raise ValueError("Equal sequence and target token lengths are required")
    sequence, target = lengths.pop()
    if max(sequence, sequence - target + cfg["max_new_tokens"] - 1) > model["context_length"]:
        raise ValueError("Insufficient model context for training or decoding")
    registry = DatasetRegistry()
    for key, rows in corpus.items():
        registry.register_synthetic(*key.split("@"), rows)
    samples = {s: _sample(registry, {"up@v1": 1, "down@v1": 1}, size, s) for s in seeds}
    return samples, held_out, (sequence, target)


def _supervision(base, flipped_initials):
    sample = deepcopy(base)
    audit = []
    for row in sample["rows"]:
        initial, goal = row["metadata"]["initial"], row["metadata"]["goal"]
        clean = row["target"]
        if row["split"] != "TRAIN" or clean != f"add {goal - initial:+d}" or abs(goal - initial) != 1:
            raise ValueError("Expected an oracle-correct synthetic training row")
        flipped = initial in flipped_initials
        target = f"add {initial - goal:+d}" if flipped else clean
        world = CounterTools(initial)
        _, stop, correct = _execute(world, goal, target, True, over_budget=False)
        if correct == flipped or len(lm.target_ids(clean)) != len(lm.target_ids(target)):
            raise ValueError("Intervention changed the token budget or disagrees with the execution oracle")
        row.update(target=target, quality=float(correct))
        audit.append({"task_id": row["task_id"], "clean_target": clean, "training_target": target,
                      "flipped": flipped, "goal": goal, "executed_final_state": world.value, "outcome": stop})
    sample["report"].update(clean_selected_sha256=base["report"]["selected_sha256"], selected_sha256=digest(sample["rows"]))
    return sample, audit


def _design(cfg, kind, held_out, samples):
    factor = FACTORS[kind]
    levels = ({"clean": [], "flipped": cfg["corrupt_initials"]} if kind == "data_quality" else
              {"baseline_width": cfg["model"]["width"], "larger_width": cfg["alternative_width"]})
    settings = {
        "model": {"architecture": "GPT2LMHeadModel", "device": "cpu", "codec": lm.CODEC, **cfg["model"]},
        "dataset": {"generator": "counter-sft-v1", "train_initials": cfg["train_initials"], "flipped_initials": [],
                    "held_out_sha256": digest(held_out), "clean_selections_sha256": {
                        str(seed): sample["report"]["selected_sha256"] for seed, sample in samples.items()}},
        "prompt": "counter-sft-v1", "reward": "none during training",
        "training": {**cfg["training"], "optimizer": "AdamW", "weight_decay": 0.0},
        "sampling": "all synthetic training prompts, balanced and ordered by the paired seed",
        "evaluation": {"decoder": "unconstrained greedy", "max_new_tokens": cfg["max_new_tokens"],
                       "eval_initials": cfg["eval_initials"], "oracle": "counter terminal state"},
        "environment": "in_memory_counter", "tools": ["add"], "task_ids": [r["task_id"] for r in held_out],
    }
    hypothesis = ("Injecting signed-action target errors changes held-out instruction following."
                  if kind == "data_quality" else "Increasing hidden width changes held-out execution at a fixed token budget.")
    return {"study": f"CPU counter SFT {kind}", "kind": kind, "settings": settings,
            "hypothesis": hypothesis, "seeds": cfg["seeds"], "factors": [factor],
            "variants": {name: {factor: value} for name, value in levels.items()}}


def run_factors(config_path, output, *, command):
    raw = Path(config_path).read_bytes()
    cfg = json.loads(raw)
    samples, held_out, lengths = _prepare(cfg)
    output = Path(output)
    binding = source_binding()
    snapshot = _source_snapshot(binding["source_sha256"])
    binding.update(study_config_sha256=sha256(raw).hexdigest(), source_archive_sha256=sha256(snapshot).hexdigest(),
                   packages={p: version(p) for p in ("torch", "transformers", "safetensors")})
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "input_config.json", raw)
    write_new(output / "source_snapshot.tar.gz", snapshot)

    def train(config, directory):
        seed, settings = config["seed"], config["settings"]
        sample, audit = _supervision(samples[seed], settings["dataset"]["flipped_initials"])
        dims = {k: settings["model"][k] for k in cfg["model"]}
        model = lm.new_model(seed, dims)
        save_json(directory / "label_audit.json", audit)
        result = _fit_and_evaluate(model, sample, held_out, directory, initial=lm.weights_sha256(model),
                                   training=cfg["training"], budget=cfg["max_new_tokens"], lengths=lengths, measure_cpu=True)
        result["artifacts"].append("label_audit.json")
        result["metrics"].update(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                 checkpoint_weight_bytes=(directory / "checkpoint/model.safetensors").stat().st_size,
                                 incorrect_training_labels=sum(row["flipped"] for row in audit))
        return result

    with lm.cpu_session():
        return {kind: run_study(output / kind, _design(cfg, kind, held_out, samples), train, command=command, binding=binding)
                for kind in FACTORS}


def verify_factors(output):
    """Check all run hashes, regenerate labels and pairing, and compare the shared baseline twice."""
    output = Path(output)
    cfg = read_json(output / "input_config.json")
    samples, held_out, lengths = _prepare(cfg)
    base_runs = {}
    reports = {}
    for kind, factor in FACTORS.items():
        study = output / kind
        archived = read_json(study / "report/comparison.json")
        report = compare(study / "runs", [r["run_id"] for r in archived["runs"]])
        expected = _design(cfg, kind, held_out, samples)
        if (report != archived or report["design"]["kind"] != kind or report["design"]["factors"] != [factor]
                or report["levels"] != expected["variants"] or
                {(r["seed"], r["variant"]) for r in report["runs"]} != {(s, v) for s in cfg["seeds"] for v in expected["variants"]}):
            raise ValueError("Invalid paired research design or results")
        binding = report["design"]["source"]
        if (binding["study_config_sha256"] != file_hash(output / "input_config.json")
                or binding["source_archive_sha256"] != file_hash(output / "source_snapshot.tar.gz")):
            raise ValueError("Study config or source snapshot digest mismatch")
        for run in report["runs"]:
            seed, variant = run["seed"], run["variant"]
            path = study / "runs" / run["run_id"]
            flipped = cfg["corrupt_initials"] if variant == "flipped" else []
            sample, audit = _supervision(samples[seed], flipped)
            if read_json(path / "selected.json") != sample["rows"] or read_json(path / "label_audit.json") != audit:
                raise ValueError("Materialized training rows differ from the declared intervention")
            training = read_json(path / "training.json")
            initial = training["initial_sha256"]
            size = len(sample["rows"]) * cfg["training"]["epochs"]
            metrics = run["values"]
            if (metrics["optimizer_steps"] != size // cfg["training"]["batch_size"]
                    or (metrics["sequence_tokens"], metrics["supervised_tokens"]) != (size * lengths[0], size * lengths[1])):
                raise ValueError("Observed training budgets differ from design")
            model = base_runs.setdefault(seed, {})
            model[variant] = (initial, training["final_sha256"], tuple(training["optimizer_step_losses"]), metrics["trainable_parameters"])
        reports[kind] = report
    for runs in base_runs.values():
        if (runs["clean"] != runs["baseline_width"] or runs["clean"][0] != runs["flipped"][0]
                or runs["larger_width"][-1] <= runs["baseline_width"][-1]):
            raise ValueError("Shared baseline, paired initial weights or measured parameter counts differ")
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    command = [sys.executable, "-m", "research_infra.sft_factors", *(sys.argv[1:] if argv is None else argv)]
    reports = verify_factors(args.verify) if args.verify else run_factors(args.config, args.output, command=command)
    print(json.dumps({kind: len(report["runs"]) for kind, report in reports.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
