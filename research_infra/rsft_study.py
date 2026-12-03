"""Generate and verify candidates once per seed, then compare RSFT against its frozen student."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from contracts.json_io import canonical
from contracts.provenance import ROOT, digest
from . import sft_lm as lm
from ._artifact_io import write_new
from .counter_sources import bind_counter_sources
from .rsft_candidates import sample_groups
from .rsft_fit import fit_selected, prepare_selection
from .sft_counter import make_corpus
from .sft_mixture import _evaluate, _source_snapshot
from .studies import run_study
from .tracker import save_json, sha256 as file_sha256, source_binding


DEFAULT_CONFIG = ROOT / "configs/research_rsft_cpu_v1.json"


def _inputs(cfg):
    fields = {"schema_version", "source_study", "source_comparison_sha256", "student_variant", "seeds",
              "rollout_initials", "eval_initials", "candidates_per_prompt", "temperature", "max_new_tokens",
              "train_examples", "batch_size", "epochs", "learning_rate"}
    if set(cfg) != fields or cfg["schema_version"] != "counter-rsft-study-v1":
        raise ValueError("Expected a counter-rsft-study-v1 configuration")
    if (any(type(cfg[k]) is not int or cfg[k] < 1 for k in
            ("candidates_per_prompt", "max_new_tokens", "train_examples", "batch_size", "epochs"))
            or cfg["candidates_per_prompt"] < 2 or cfg["train_examples"] % cfg["batch_size"]):
        raise ValueError("Expected a multi-candidate pool and a budget of complete training batches")
    if any(type(cfg[k]) not in (int, float) or not math.isfinite(cfg[k]) or cfg[k] <= 0
           for k in ("temperature", "learning_rate")):
        raise ValueError("Temperature and learning rate must be positive and finite")
    seeds = cfg["seeds"]
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Distinct integer sampling seeds required")
    if not isinstance(cfg["student_variant"], str) or not cfg["student_variant"].strip():
        raise ValueError("A named source student variant is required")
    corpora, evaluations = make_corpus(cfg["rollout_initials"], cfg["eval_initials"])
    tasks = [{k: r[k] for k in ("task_id", "input", "split", "metadata")}
             for pair in zip(corpora["up@v1"], corpora["down@v1"], strict=True) for r in pair]
    return tasks, evaluations


def _prepare_pool(root, output, seed, source, tasks, cfg):
    started = perf_counter()
    checkpoint = root / "runs" / source["run_id"] / "checkpoint"
    model = lm.load_checkpoint(checkpoint)
    if lm.weights_sha256(model) != source["weights_sha256"]:
        raise ValueError("Source model hash differs from the bound sampler")
    path = output / "pools" / f"seed-{seed}.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        def record(group):
            stream.write(canonical(group) + "\n")
            stream.flush()

        groups = sample_groups(model, tasks, seed=seed, group_size=cfg["candidates_per_prompt"],
                               temperature=cfg["temperature"], max_new_tokens=cfg["max_new_tokens"], on_group=record)
    if ([g["task_id"] for g in groups] != [r["task_id"] for r in tasks]
            or any(len(g["candidates"]) != cfg["candidates_per_prompt"] or g["model_sha256"] != source["weights_sha256"]
                   for g in groups)):
        raise ValueError("Incomplete candidate pool or mismatched sampler")
    selection = prepare_selection(groups, seed=seed, train_examples=cfg["train_examples"])
    directions = {}
    for group in groups:
        direction = "up" if group["goal"] > group["initial"] else "down"
        counts = directions.setdefault(direction, Counter())
        counts.update(candidates=len(group["candidates"]), passed=len(group["retained_ids"]),
                      prompts=1, prompts_with_success=int(bool(group["retained_ids"])))
    totals = {"candidates": sum(len(g["candidates"]) for g in groups), "passed": sum(len(g["retained_ids"]) for g in groups),
              "direction_counts": directions, "sampling_and_selection_seconds": perf_counter() - started}
    binding = {"file": path.relative_to(output).as_posix(), "sha256": file_sha256(path),
               "selected_sha256": digest(selection["rows"]), "source_run_id": source["run_id"],
               "source_weights_sha256": source["weights_sha256"]}
    return selection, binding, totals


def run_rsft(config_path, output, *, command, source_study=None):
    cfg_path, output = Path(config_path), Path(output)
    if output.exists():
        raise FileExistsError(output)
    raw = cfg_path.read_bytes()
    cfg = json.loads(raw)
    tasks, evaluation = _inputs(cfg)
    root = (Path(source_study) if source_study is not None else cfg_path.resolve().parent / cfg["source_study"]).resolve()
    models = bind_counter_sources(root, cfg, {"student": cfg["student_variant"]}, tasks, evaluation)
    code = source_binding()
    code["packages"] = {p: version(p) for p in ("torch", "transformers", "safetensors")}
    snapshot = _source_snapshot(code["source_sha256"])
    code.update(source_archive_sha256=sha256(snapshot).hexdigest(), study_config_sha256=sha256(raw).hexdigest())
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "input_config.json", raw)
    write_new(output / "source_snapshot.tar.gz", snapshot)
    (output / "pools").mkdir()
    selections, bindings, summaries = {}, {}, {}
    with lm.cpu_session():
        for seed in cfg["seeds"]:
            source = models[str(seed)]["student"]
            selections[seed], bindings[str(seed)], summaries[str(seed)] = _prepare_pool(root, output, seed, source, tasks, cfg)
    save_json(output / "preparation.json", {"bindings": bindings, "summary": summaries})

    recipe = {k: cfg[k] for k in ("batch_size", "epochs", "learning_rate")}
    settings = {
        "model": {"device": "cpu", "architecture": "GPT2LMHeadModel", "source_models_by_seed": models},
        "dataset": {"pools": bindings, "rollout_initials": cfg["rollout_initials"], "eval_initials": cfg["eval_initials"],
                    "held_out_sha256": digest(evaluation), "source_comparison_sha256": cfg["source_comparison_sha256"]},
        "prompt": {"generator": "counter-sft-v1", "codec": lm.CODEC},
        "training": {"method": "frozen_student", "optimizer": "AdamW", "weight_decay": 0, "unique_rows": cfg["train_examples"],
                     "selection": "seeded uniform selection after per-prompt emitted-token deduplication", **recipe},
        "sampling": {k: cfg[k] for k in ("candidates_per_prompt", "temperature", "max_new_tokens")},
        "reward": "1 for verified EOS-terminated action reaching the target state, else 0; retain score 1",
        "evaluation": {"decode": "unconstrained greedy", "max_new_tokens": cfg["max_new_tokens"], "oracle": "counter final state"},
        "environment": "in_memory_counter", "tools": ["add"], "task_ids": [r["task_id"] for r in evaluation],
    }
    design = {"study": "Execution-filtered rejection sampling on a CPU counter student", "kind": "training_algorithm",
              "hypothesis": "Fine-tuning on verified student samples changes greedy execution on fresh counter tasks.",
              "settings": settings, "factors": ["training.method"], "seeds": cfg["seeds"],
              "variants": {k: {"training.method": k} for k in ("frozen_student", "execution_rsft")}}

    def train(config, directory):
        seed = config["seed"]
        source = models[str(seed)]["student"]
        checkpoint = root / "runs" / source["run_id"] / "checkpoint"
        model = lm.load_checkpoint(checkpoint)
        initial = lm.weights_sha256(model)
        if initial != source["weights_sha256"]:
            raise ValueError("Sampler and training initialization differ")
        pool = bindings[str(seed)]
        selection = selections[seed]
        if file_sha256(output / pool["file"]) != pool["sha256"] or digest(selection["rows"]) != pool["selected_sha256"]:
            raise ValueError("Candidate evidence or selected rows changed after sampling")
        before = _evaluate(model, evaluation, directory, "before", initial, cfg["max_new_tokens"])
        update = config["settings"]["training"]["method"] == "execution_rsft"
        metrics = fit_selected(model, selection, training=recipe, update=update, run_id=directory.name, directory=directory)
        final = lm.weights_sha256(model)
        artifacts = ["selection.json", "consumption.json", "fitting.json", "before.json", "before.jsonl", "after.json", "after.jsonl"]
        if metrics["optimizer_steps"]:
            if not update:
                raise ValueError("Frozen student reported an optimizer update")
            checkpoint = directory / "checkpoint"
            lm.save_checkpoint(model, checkpoint)
            artifacts.extend(p.relative_to(directory).as_posix() for p in sorted(checkpoint.iterdir()) if p.is_file())
        elif final != initial:
            raise ValueError("Weights changed without a recorded optimizer update")
        loaded = lm.load_checkpoint(checkpoint)
        if lm.weights_sha256(loaded) != final:
            raise ValueError("Final student and reloaded checkpoint disagree")
        after = _evaluate(loaded, evaluation, directory, "after", final, cfg["max_new_tokens"])
        metrics.update({f"{stage}.{name}": v for stage, data in (("before", before), ("after", after)) for name, v in data.items()})
        return {"metrics": metrics, "cost_usd": 0.0, "artifacts": artifacts}

    with lm.cpu_session():
        return run_study(output / "training", design, train, command=command, binding=code)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-study", type=Path, help="alternate directory containing the same frozen input")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    command = [sys.executable, "-m", "research_infra.rsft_study", *(sys.argv[1:] if argv is None else argv)]
    report = run_rsft(args.config, args.output, command=command, source_study=args.source_study)
    print(json.dumps({"runs": len(report["runs"]), "comparison": str(args.output / "training/report/comparison.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
