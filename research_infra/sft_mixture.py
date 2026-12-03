"""Train and compare CPU causal language models on paired synthetic counter mixtures."""
import argparse
from collections import Counter
from functools import partial
import gzip
from hashlib import sha256 as bytes_sha256
from importlib.metadata import version
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import tarfile
from time import process_time

from contracts.provenance import ROOT, digest
from . import sft_lm as lm
from ._artifact_io import write_new
from .datasets import DatasetRegistry, sample_mixture, with_training_consumption
from .sft_counter import evaluate_policy, make_corpus
from .studies import run_study
from .tracker import save_json, sha256, source_binding
from .trajectory import write_episodes


DEFAULT_CONFIG = ROOT / "configs/research_sft_mixture_v1.json"
TRAIN_SOURCES = {"up@v1", "down@v1"}


def _positive(value):
    return type(value) is int and value > 0


def _prepare(config):
    fields = {"schema_version", "seeds", "train_initials", "eval_initials", "size",
              "variants", "model", "training", "max_new_tokens"}
    if set(config) != fields or config["schema_version"] != "counter-sft-mixture-v1":
        raise ValueError("Expected a counter-sft-mixture-v1 configuration")
    model, training = config["model"], config["training"]
    if (set(model) != {"context_length", "width", "heads", "layers"} or not all(map(_positive, model.values()))
            or model["width"] % model["heads"]):
        raise ValueError("Supply positive GPT-2 dimensions with width divisible by heads")
    if (set(training) != {"batch_size", "epochs", "learning_rate"} or not _positive(training["epochs"])
            or not _positive(training["batch_size"]) or not _positive(config["size"])
            or config["size"] % training["batch_size"]):
        raise ValueError("The per-epoch row budget must contain complete training batches")
    lr = training["learning_rate"]
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a positive finite learning rate")
    if not _positive(config["max_new_tokens"]):
        raise ValueError("A positive greedy decoding budget is required")
    seeds = config["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(type(s) is int and 0 <= s < 2**63 for s in seeds):
        raise ValueError("Supply integer initialization and sampling seeds")
    corpora, held_out = make_corpus(config["train_initials"], config["eval_initials"])
    registry = DatasetRegistry()
    for key, rows in corpora.items():
        registry.register_synthetic(*key.split("@"), rows)
    train = [r for source in TRAIN_SOURCES for r in corpora[source]]
    if {r["input"] for r in train}.intersection(r["input"] for r in held_out):
        raise ValueError("An evaluation prompt also occurs in training")
    lengths = {lm.token_counts(row) for row in train + held_out}
    if len(lengths) != 1:
        raise ValueError("The paired study requires equal sequence and target lengths")
    sequence, target = lengths.pop()
    if max(sequence, sequence - target + config["max_new_tokens"] - 1) > model["context_length"]:
        raise ValueError("Context limit cannot fit training or the declared decoding budget")
    variants = {}
    quotas = set()
    for name, weights in config["variants"].items():
        if set(weights) != TRAIN_SOURCES:
            raise ValueError("Declare both training sources; evaluation data is never sampled")
        sample = _sample(registry, weights, config["size"], seeds[0])
        quota = tuple(sample["report"]["by_source"][s]["sampled"] for s in sorted(TRAIN_SOURCES))
        if quota in quotas:
            raise ValueError("Two variants select the same realized source quotas")
        quotas.add(quota)
        variants[name] = {"sampling.weights": weights}
    if len(variants) < 2:
        raise ValueError("A mixture comparison requires at least two distinct variants")
    return registry, held_out, variants, (sequence, target)


def _sample(registry, weights, size, seed):
    return sample_mixture(registry, {**weights, "eval@v1": 0}, size=size, seed=seed, mode="manual",
                          token_counter=lm.token_counts, tokenizer_id=lm.CODEC)


def _source_snapshot(hashes):
    """One copy per study makes uncommitted research modules reproducible."""
    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, expected in sorted(hashes.items()):
            data = (ROOT / name).read_bytes()
            if bytes_sha256(data).hexdigest() != expected:
                raise ValueError(f"Source changed during capture: {name}")
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, BytesIO(data))
    return gzip.compress(buffer.getvalue(), mtime=0)


def _evaluate(model, rows, directory, stage, model_hash, budget):
    episodes, evidence, metrics, coverage = evaluate_policy(
        rows, partial(lm.predict, model), partial(lm.target_nll, model),
        run_id=directory.name, model_name="cpu-gpt2-" + model_hash, max_new_tokens=budget, stage=stage,
    )
    write_episodes(directory / f"{stage}.jsonl", episodes)
    save_json(directory / f"{stage}.json", {"model_sha256": model_hash, "metrics": metrics,
                                            "metric_details": coverage, "predictions": evidence})
    return metrics


def _check_consumption(sample, events, report, losses, settings, lengths):
    epochs = settings["training"]["epochs"]
    batch_size = settings["training"]["batch_size"]
    expected = Counter({(row["source"], row["id"]): epochs for row in sample["rows"]})
    consumed = Counter((row["source"], row["id"]) for event in events for row in event["rows"])
    examples = epochs * len(sample["rows"])
    if (consumed != expected or len(events) != examples // batch_size or len(losses) != len(events)
            or any(len(event["rows"]) != batch_size for event in events)
            or any(not math.isfinite(loss) for loss in losses)
            or report["actual_training_tokens"] != examples * lengths[0]
            or report["actual_supervised_tokens"] != examples * lengths[1]):
        raise ValueError("Observed optimizer updates, source exposures or token counts differ from the fixed budget")


def _fit_and_evaluate(model, sample, held_out, directory, *, initial, training, budget, lengths, measure_cpu=False):
    """Fit, account for each actual exposure, reload the checkpoint and execute held-out actions."""
    save_json(directory / "selected.json", sample["rows"])
    before = _evaluate(model, held_out, directory, "before", initial, budget)
    started = process_time()
    events, losses = lm.fit(model, sample, training)
    fit_cpu_seconds = process_time() - started
    event_log = {"schema_version": "sft-consumption-v1", "completed": True, "run_id": directory.name,
                 "selected_sha256": sample["report"]["selected_sha256"], "tokenizer_id": lm.CODEC,
                 "microbatch_count": len(events), "microbatches": events}
    consumption = directory / "consumption.json"
    save_json(consumption, event_log)
    report = with_training_consumption(sample, consumption, expected_log_sha256=sha256(consumption),
                                       run_id=directory.name)
    _check_consumption(sample, events, report, losses, {"training": training}, lengths)
    checkpoint = directory / "checkpoint"
    final = lm.weights_sha256(model)
    lm.save_checkpoint(model, checkpoint)
    loaded = lm.load_checkpoint(checkpoint)
    if initial == final or final != lm.weights_sha256(loaded):
        raise ValueError("Training must update weights and reproduce those weights from the checkpoint")
    after = _evaluate(loaded, held_out, directory, "after", final, budget)
    save_json(directory / "training.json", {"initial_sha256": initial, "final_sha256": final,
                                            "optimizer_step_losses": losses, "mixture": report})
    metrics = {f"{stage}.{key}": value for stage, scores in (("before", before), ("after", after))
               for key, value in scores.items()}
    metrics.update(optimizer_steps=len(losses), supervised_tokens=report["actual_supervised_tokens"],
                   sequence_tokens=report["actual_training_tokens"])
    if measure_cpu:
        metrics["fit_cpu_seconds"] = fit_cpu_seconds
    artifacts = ["selected.json", "consumption.json", "training.json", "before.json", "after.json",
                 "before.jsonl", "after.jsonl"]
    artifacts += [file.relative_to(directory).as_posix() for file in sorted(checkpoint.iterdir()) if file.is_file()]
    return {"metrics": metrics, "artifacts": artifacts, "cost_usd": 0.0}


def run_mixture(config_path, output, *, command):
    raw = Path(config_path).read_bytes()
    cfg = json.loads(raw.decode("utf-8-sig"))
    registry, held_out, variants, lengths = _prepare(cfg)
    binding = source_binding()
    binding["packages"] = {p: version(p) for p in ("torch", "transformers", "safetensors")}
    binding["study_config_sha256"] = bytes_sha256(raw).hexdigest()
    snapshot = _source_snapshot(binding["source_sha256"])
    binding["source_archive_sha256"] = bytes_sha256(snapshot).hexdigest()
    scenario = {
        "model": {"architecture": "GPT2LMHeadModel", "device": "cpu", "dtype": "float32",
                  "initialization": "random per paired seed", "dropout": 0, **cfg["model"]},
        "dataset": {"sources": {s: registry.read(s)[1] for s in sorted(TRAIN_SOURCES | {"eval@v1"})},
                    "train_initials": cfg["train_initials"], "eval_initials": cfg["eval_initials"],
                    "held_out_sha256": digest(held_out)},
        "prompt": {"generator": "counter-sft-v1", "codec": lm.CODEC},
        "training": {**cfg["training"], "optimizer": "AdamW", "weight_decay": 0.0,
                     "loss": "causal_target_cross_entropy", "epoch_order": "repeat initial sample order"},
        "evaluation": {"decoder": "unconstrained_greedy", "max_new_tokens": cfg["max_new_tokens"],
                       "protocol": "before and reloaded final checkpoint", "task_oracle": "counter terminal state"},
        "sampling": {"mode": "manual", "size": cfg["size"], "weights": {}, "seed": "run.seed"},
        "reward": "none during training", "tools": ["add"], "environment": "in_memory_counter",
        "task_ids": [r["task_id"] for r in held_out],
    }
    design = {"study": "CPU SFT data mixture", "kind": "data_mixture",
              "hypothesis": "Changing the up/down action mix affects greedy execution on balanced unseen counters.",
              "settings": scenario, "factors": ["sampling.weights"], "seeds": cfg["seeds"], "variants": variants}
    initial_by_seed = {}

    def train(run_config, directory):
        seed = run_config["seed"]
        settings = run_config["settings"]
        sampling = settings["sampling"]
        if not initial_by_seed:
            # run_study executes sequentially and owns this fresh study root.
            write_new(Path(output) / "input_config.json", raw)
            write_new(Path(output) / "source_snapshot.tar.gz", snapshot)
        sample = _sample(registry, sampling["weights"], sampling["size"], seed)
        model = lm.new_model(seed, cfg["model"])
        initial = lm.weights_sha256(model)
        if initial_by_seed.setdefault(seed, initial) != initial:
            raise ValueError("Paired variants do not start at identical weights")
        return _fit_and_evaluate(model, sample, held_out, directory, initial=initial,
                                 training=cfg["training"], budget=cfg["max_new_tokens"], lengths=lengths)

    with lm.cpu_session():
        return run_study(output, design, train, command=command, binding=binding)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    command = [sys.executable, "-m", "research_infra.sft_mixture", *(sys.argv[1:] if argv is None else argv)]
    report = run_mixture(args.config, args.output, command=command)
    print(json.dumps({"runs": len(report["runs"]), "comparison": str(args.output / "report/comparison.md")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
