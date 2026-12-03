"""Compare on-policy distillation against a frozen student using local CPU counter checkpoints."""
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
from .counter_sources import bind_counter_sources
from .local_teacher import LocalTeacher
from .opd_cpu import run_opd, score_fixed
from .sft_counter import make_corpus
from .sft_mixture import _evaluate, _source_snapshot
from .studies import run_study
from .tracker import read_json, save_json, source_binding


DEFAULT_CONFIG = ROOT / "configs/research_opd_cpu_v1.json"


def _inputs(cfg):
    fields = {"schema_version", "source_study", "source_comparison_sha256", "seeds", "teacher_variant",
              "student_variant", "rollout_initials", "eval_initials", "steps", "batch_size", "learning_rate",
              "max_new_tokens"}
    if set(cfg) != fields or cfg["schema_version"] != "counter-opd-study-v1":
        raise ValueError("Expected a counter-opd-study-v1 configuration")
    if not all(type(cfg[k]) is int and cfg[k] > 0 for k in ("steps", "batch_size", "max_new_tokens")):
        raise ValueError("Positive rollout and update budgets required")
    lr = cfg["learning_rate"]
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a positive finite learning rate")
    if not all(isinstance(cfg[k], str) and cfg[k].strip() for k in ("student_variant", "teacher_variant")):
        raise ValueError("Name both source model variants")
    if cfg["teacher_variant"] == cfg["student_variant"]:
        raise ValueError("Select distinct teacher and student source variants for this comparison")
    seeds = cfg["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct source checkpoint seeds")
    corpora, evaluation = make_corpus(cfg["rollout_initials"], cfg["eval_initials"])
    prompts = [{"task_id": row["task_id"], "input": row["input"]}
               for pair in zip(corpora["up@v1"], corpora["down@v1"], strict=True) for row in pair]
    if cfg["batch_size"] > len(prompts):
        raise ValueError("Batch size exceeds the number of distinct OPD prompts")
    return prompts, evaluation


def _fixed_kl(student, teacher, reference):
    rows = []
    for item in reference:
        values = score_fixed(student, teacher, episode_id=item["episode_id"], prompt_ids=item["input_ids"],
                             generated_ids=item["generated_ids"])
        if len(values) != len(item["generated_ids"]) or not all(math.isfinite(v) for v in values):
            raise ValueError("Fixed-prefix KL must cover every original student emission")
        rows.append({"task_id": item["task_id"], "token_kl": list(values)})
    count = sum(len(r["token_kl"]) for r in rows)
    return rows, math.fsum(v for r in rows for v in r["token_kl"]) / count, count


def _run_pair(directory, pair, root, cfg, prompts, evaluation, update):
    def path(role):
        return root / "runs" / pair[role]["run_id"] / "checkpoint"

    teacher = LocalTeacher(path("teacher"), expected_model_sha256=pair["teacher"]["weights_sha256"])
    student = lm.load_checkpoint(path("student"))
    initial = lm.weights_sha256(student)
    if initial != pair["student"]["weights_sha256"]:
        raise ValueError("Student weights differ from the selected checkpoint")
    budget = cfg["max_new_tokens"]
    before = _evaluate(student, evaluation, directory, "before", initial, budget)
    reference = read_json(directory / "before.json")["predictions"]
    kl_before, initial_kl, fixed_tokens = _fixed_kl(student, teacher, reference)
    with (directory / "rounds.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        def record(step):
            stream.write(canonical(step) + "\n")
            stream.flush()

        rounds = run_opd(student, teacher, prompts, steps=cfg["steps"], batch_size=cfg["batch_size"],
                         learning_rate=cfg["learning_rate"], max_new_tokens=budget, update_student=update,
                         on_step=record)
    final = lm.weights_sha256(student)
    chain = initial
    for index, step in enumerate(rounds, start=1):
        if (step["step"] != index or step["student_before_sha256"] != chain or step["updated"] is not update
                or len(step["rollouts"]) != cfg["batch_size"] or step["teacher_sha256"] != teacher.model_version):
            raise ValueError("Invalid rollout budget, model version chain or optimizer record")
        chain = step["student_after_sha256"]
    if len(rounds) != cfg["steps"] or final != chain or (not update and final != initial):
        raise ValueError("Recorded rounds do not account for the final student")
    checkpoint = directory / "checkpoint"
    if update:
        lm.save_checkpoint(student, checkpoint)
        loaded = lm.load_checkpoint(checkpoint)
    else:
        # The unchanged content-addressed source is already a saved checkpoint.
        loaded = lm.load_checkpoint(path("student"))
    if lm.weights_sha256(loaded) != final:
        raise ValueError("Reloaded student differs from final weights")
    after = _evaluate(loaded, evaluation, directory, "after", final, budget)
    kl_after, final_kl, _ = _fixed_kl(loaded, teacher, reference)
    teacher.verify_frozen()
    save_json(directory / "fixed_kl.json", {"reference": "before.json/predictions: input_ids and generated_ids",
                                             "tokens": fixed_tokens, "teacher": teacher.model_version,
                                             "before": kl_before, "after": kl_after})
    save_json(directory / "training.json", {"student_initial_sha256": initial, "student_final_sha256": final,
              "teacher_sha256": teacher.model_version, "source_pair": pair,
              "checkpoint": "checkpoint" if update else "source_pair.student",
              "algorithm": "on_policy_forward_kl" if update else "frozen_student"})
    metrics = {f"{stage}.{name}": value for stage, scores in (("before", before), ("after", after))
               for name, value in scores.items()}
    metrics.update(before_fixed_kl=initial_kl, after_fixed_kl=final_kl, fixed_kl_token_count=fixed_tokens,
                   rollout_tokens=sum(s["token_count"] for s in rounds), optimizer_steps=sum(s["updated"] for s in rounds))
    artifacts = ["before.json", "before.jsonl", "after.json", "after.jsonl", "rounds.jsonl", "training.json", "fixed_kl.json"]
    if update:
        artifacts += [f.relative_to(directory).as_posix() for f in sorted(checkpoint.iterdir()) if f.is_file()]
    return {"metrics": metrics, "artifacts": artifacts, "cost_usd": 0.0}


def run_study_from_config(config_path, output, *, command, source_study=None):
    config_path, output = Path(config_path), Path(output)
    if output.exists():
        raise FileExistsError(output)
    raw = config_path.read_bytes()
    cfg = json.loads(raw)
    prompts, evaluation = _inputs(cfg)
    root = (Path(source_study) if source_study is not None else config_path.resolve().parent / cfg["source_study"]).resolve()
    roles = {r: cfg[r + "_variant"] for r in ("teacher", "student")}
    pairs = bind_counter_sources(root, cfg, roles, prompts, evaluation)
    settings = {
        "model": {"architecture": "GPT2LMHeadModel", "device": "cpu", "checkpoint_pairs_by_seed": pairs},
        "dataset": {"source_comparison_sha256": cfg["source_comparison_sha256"], "rollout_prompts": prompts,
                    "eval_initials": cfg["eval_initials"], "eval_rows_sha256": digest(evaluation)},
        "prompt": {"generator": "counter-sft-v1", "codec": lm.CODEC},
        "training": {"method": "frozen_student", "loss": "mean over generated tokens of KL(teacher || student)",
                     "steps": cfg["steps"], "batch_size": cfg["batch_size"], "learning_rate": cfg["learning_rate"],
                     "optimizer": "AdamW", "weight_decay": 0.0},
        "sampling": {"decoder": "fresh unconstrained greedy", "max_new_tokens": cfg["max_new_tokens"]},
        "evaluation": {"actions": "greedy free decoding and execution", "kl": "same before-student causal prefixes"},
        "reward": "unused; task success measured in evaluation", "tools": ["add"], "environment": "in_memory_counter",
        "task_ids": [r["task_id"] for r in evaluation],
    }
    design = {"study": "Local teacher on-policy distillation", "kind": "training_algorithm",
              "hypothesis": "Updating on the student's own generated positions reduces divergence from its paired teacher.",
              "settings": settings, "seeds": cfg["seeds"], "factors": ["training.method"],
              "variants": {k: {"training.method": k} for k in ("frozen_student", "on_policy_forward_kl")}}
    binding = source_binding()
    binding["packages"] = {p: version(p) for p in ("torch", "transformers", "safetensors")}
    snapshot = _source_snapshot(binding["source_sha256"])
    binding.update(source_archive_sha256=sha256(snapshot).hexdigest(), study_config_sha256=sha256(raw).hexdigest())

    def workload(run_config, directory):
        if run_config["variant"] == "frozen_student" and run_config["seed"] == cfg["seeds"][0]:
            write_new(output / "input_config.json", raw)
            write_new(output / "source_snapshot.tar.gz", snapshot)
        update = run_config["settings"]["training"]["method"] == "on_policy_forward_kl"
        return _run_pair(directory, pairs[str(run_config["seed"])], root, cfg, prompts, evaluation, update)

    with lm.cpu_session():
        return run_study(output, design, workload, command=command, binding=binding)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-study", type=Path, help="relocated source archive; its declared digest must match")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    command = [sys.executable, "-m", "research_infra.opd_study", *(sys.argv[1:] if argv is None else argv)]
    report = run_study_from_config(args.config, args.output, command=command, source_study=args.source_study)
    print(json.dumps({"runs": len(report["runs"]), "comparison": str(args.output / "report/comparison.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
