"""Independently reproduce the eight CPU SFT factor runs from the frozen input.

Run from a checkout containing the prior audited counter decoder/oracle. The
default is read-only. --write-report accepts a new destination only.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
import tarfile

import torch
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel


CONFIG_SHA = "e135d42a703a89db8ca7b23b92f4a61f322874b9a5f8fbd7ef76f317bfdc31d3"
HELPER_SHA = "13f82351728376afc97d0a89eaaa241a38079d892421f8828560dfa0170b17a6"
LEVELS = {"data_quality": {"clean", "flipped"}, "model_size": {"baseline_width", "larger_width"}}


def independent_counter_helpers(root):
    path = root / "experiments/20261201_dpo_ppo_cpu_v1/verify_numeric.py"
    if sha256(path.read_bytes()).hexdigest() != HELPER_SHA:
        raise ValueError("Prior independent counter oracle digest mismatch")
    spec = importlib.util.spec_from_file_location("independent_counter_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_model(seed, dimensions):
    config = GPT2Config(
        vocab_size=260, n_positions=dimensions["context_length"], n_embd=dimensions["width"],
        n_layer=dimensions["layers"], n_head=dimensions["heads"], resid_pdrop=0.0, embd_pdrop=0.0,
        attn_pdrop=0.0, pad_token_id=256, bos_token_id=257, eos_token_id=259, use_cache=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return GPT2LMHeadModel(config).float().cpu().eval()


def canonical_rows(cfg, seed, flipped):
    rng = random.Random(seed)
    # Each source contributes its whole population without replacement, then
    # the two source permutations are shuffled together before any labels change.
    initial = sorted(cfg["train_initials"])
    order = [(direction, i) for direction in ("down", "up") for i in rng.sample(initial, len(initial))]
    rng.shuffle(order)
    rows, audits = [], []
    for direction, initial in order:
        sign = 1 if direction == "up" else -1
        bad = initial in flipped
        delta = -sign if bad else sign
        identity = f"{direction}-{initial:02d}"
        clean, target = f"add {sign:+d}", f"add {delta:+d}"
        rows.append({
            "id": identity, "task_id": identity, "input": f"{'raise' if sign == 1 else 'lower'} counter from {initial:02d}",
            "target": target, "data_type": direction, "difficulty": "easy", "quality": float(not bad),
            "split": "TRAIN", "group_ids": [f"counter-{initial:02d}"], "source": f"{direction}@v1",
            "metadata": {"initial": initial, "goal": initial + sign},
        })
        audits.append({
            "task_id": identity, "clean_target": clean, "training_target": target, "flipped": bad,
            "goal": initial + sign, "executed_final_state": initial + delta,
            "outcome": "GOAL_MISSED" if bad else "GOAL_REACHED",
        })
    return rows, audits


def retrain(model, cfg, rows, consumption, recorded_losses):
    recipe = cfg["training"]
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"], weight_decay=0.0)
    model.train()
    budget, supervised, steps, errors = 0, 0, 0, []
    packs = consumption["microbatches"]
    for _ in range(recipe["epochs"]):
        for start in range(0, len(rows), recipe["batch_size"]):
            batch = rows[start:start + recipe["batch_size"]]
            sequences, labels, expected = [], [], []
            for row in batch:
                prefix = [257, *row["input"].encode("utf-8"), 258]
                output = [*row["target"].encode("utf-8"), 259]
                sequences.append(prefix + output)
                labels.append([-100] * len(prefix) + output)
                expected.append({"id": row["id"], "source": row["source"],
                                 "sequence_tokens": len(prefix) + len(output), "supervised_tokens": len(output)})
                budget += len(prefix) + len(output)
                supervised += len(output)
            assert packs[steps] == {"index": steps, "rows": expected}, "microbatch evidence mismatch"
            x = torch.tensor(sequences, dtype=torch.long)
            y = torch.tensor(labels, dtype=torch.long)[:, 1:]
            logits = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[:, :-1]
            loss = F.cross_entropy(logits.reshape(-1, 260), y.reshape(-1), reduction="sum") / int((y != -100).sum())
            errors.append(abs(float(loss.detach()) - recorded_losses[steps]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
    model.eval()
    assert max(errors) == 0 and len(recorded_losses) == len(packs) == steps == consumption["microbatch_count"]
    return {"optimizer_steps": steps, "sequence_tokens": budget, "supervised_tokens": supervised,
            "max_abs_step_loss_error": max(errors)}


def numeric_snapshot(rows):
    return [{k: v for k, v in r.items() if k != "greedy_latency_seconds"} for r in rows]


def check(archive):
    if not __debug__:
        raise RuntimeError("Run the numerical audit with Python assertions enabled")
    root = archive.parent.parent
    ref = independent_counter_helpers(root)
    cfg = ref.read(archive / "input_config.json")
    assert ref.file_hash(archive / "input_config.json") == CONFIG_SHA
    assert not set(cfg["train_initials"]) & set(cfg["eval_initials"])
    torch.set_num_threads(1)
    raw_sources = ref.file_hash(archive / "source_snapshot.tar.gz")
    with tarfile.open(archive / "source_snapshot.tar.gz") as tar:
        source_files = {m.name: sha256(tar.extractfile(m).read()).hexdigest() for m in tar}
    result = {"scope": "Independent GPT-2 initialization, exact corpus/label error reconstruction, CPU AdamW, "
                       "checkpoint bytes, conditional token NLL, greedy decoding and terminal state; timing excluded.",
              "schema_version": "independent-sft-factors-v1", "input_config_sha256": CONFIG_SHA,
              "independent_helper_sha256": HELPER_SHA, "source_archive_sha256": raw_sources,
              "source_files": len(source_files), "comparison_sha256": {}, "runs": []}
    baselines = {}
    for kind, levels in LEVELS.items():
        base = archive / kind
        comparison = base / "report/comparison.json"
        report = ref.read(comparison)
        result["comparison_sha256"][kind] = ref.file_hash(comparison)
        assert report["design"]["kind"] == kind
        field = "dataset.flipped_initials" if kind == "data_quality" else "model.width"
        assert report["design"]["factors"] == [field] and set(report["levels"]) == levels
        binding = report["design"]["source"]
        assert (binding["source_sha256"], binding["source_archive_sha256"], binding["study_config_sha256"]) == (
            source_files, raw_sources, CONFIG_SHA)
        keys = [(x["seed"], x["variant"]) for x in report["runs"]]
        assert len(keys) == len(set(keys)) and set(keys) == {(s, v) for s in cfg["seeds"] for v in levels}
        for run in sorted(report["runs"], key=lambda x: (x["seed"], x["variant"])):
            seed, variant = run["seed"], run["variant"]
            path = base / "runs" / run["run_id"]
            data = ref.audit_run(path, run["result_sha256"])
            dims = dict(cfg["model"])
            if variant == "larger_width":
                dims["width"] = cfg["alternative_width"]
            changed = cfg["corrupt_initials"] if variant == "flipped" else []
            rows, audit = canonical_rows(cfg, seed, changed)
            assert rows == ref.read(path / "selected.json") and audit == ref.read(path / "label_audit.json")
            train = ref.read(path / "training.json")
            consum = ref.read(path / "consumption.json")
            assert consum["completed"] is True and consum["selected_sha256"] == ref.json_hash(rows)
            model = make_model(seed, dims)
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            assert params == run["values"]["trainable_parameters"]
            version = ref.weight_hash(model)
            assert version == train["initial_sha256"]
            before = ref.confirm_eval(model, path, cfg, "before")
            fit = retrain(model, cfg, rows, consum, train["optimizer_step_losses"])
            for key in ("optimizer_steps", "sequence_tokens", "supervised_tokens"):
                assert fit[key] == run["values"][key]
            assert run["values"]["incorrect_training_labels"] == 2 * len(changed)
            final = ref.weight_hash(model)
            assert final == train["final_sha256"] == ref.weight_hash(ref.load(path / "checkpoint"))
            assert run["values"]["checkpoint_weight_bytes"] == (path / "checkpoint/model.safetensors").stat().st_size
            after = ref.confirm_eval(model, path, cfg, "after")
            result["runs"].append(dict(run_id=run["run_id"], result_sha256=run["result_sha256"], kind=kind,
                                       variant=variant, seed=seed, parameters=params, source_rows=len(rows),
                                       incorrect_labels=2 * len(changed), initial_sha256=version, final_sha256=final,
                                       artifact_hashes_verified=len(data["artifacts"]), before=before, after=after, fitting=fit))
            if variant in {"clean", "baseline_width"}:
                snapshot = (version, final, rows, train["optimizer_step_losses"],
                            numeric_snapshot(ref.read(path / "before.json")["predictions"]),
                            numeric_snapshot(ref.read(path / "after.json")["predictions"]))
                if seed in baselines:
                    assert baselines[seed] == snapshot, "Shared SFT control differs across the two studies"
                else:
                    baselines[seed] = snapshot
    result["cross_study_baselines_matched"] = len(baselines)
    result["total_optimizer_steps"] = sum(row["fitting"]["optimizer_steps"] for row in result["runs"])
    result["total_eval_generations"] = sum(row[s]["tasks"] for row in result["runs"] for s in ("before", "after"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--write-report", type=Path)
    args = parser.parse_args()
    audit = check(args.archive.resolve())
    if args.write_report:
        with args.write_report.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(audit, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(audit["total_optimizer_steps"], "optimizer steps;", audit["total_eval_generations"], "verified evaluations")
