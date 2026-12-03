from copy import deepcopy
import math

import pytest

from contracts.provenance import digest
from contracts.json_io import canonical_json_sha256
from research_infra import sft_lm as lm
from research_infra.replay import CounterTools
from research_infra.rsft_fit import fit_selected, prepare_selection
from research_infra.sft_counter import _execute, make_corpus
from research_infra.sft_token_evidence import CODEC_SHA256
from research_infra.tracker import read_json


RECIPE = {"batch_size": 2, "epochs": 2, "learning_rate": .01}


def groups(model_hash="a" * 64, *, all_fail=False):
    corpus, _ = make_corpus([12, 13], [99])
    result = []
    for task in [*corpus["up@v1"], *corpus["down@v1"]]:
        meta = task["metadata"]
        group = {"task_id": task["task_id"], "input": task["input"], **meta, "model_sha256": model_hash,
                 "source_seed": 5, "temperature": .8, "tokenizer_sha256": CODEC_SHA256,
                 "candidates": [], "retained_ids": [], "retained_token_nll": None if all_fail else 1.}
        draws = ("ddd +1",) * 3 if all_fail else (task["target"], task["target"], "ddd +1")
        for member, generated in enumerate(draws):
            env = CounterTools(meta["initial"])
            step, stop, success = _execute(env, meta["goal"], generated, True, over_budget=False)
            cid = f"{task['task_id']}/sample-{member}"
            ids = lm.target_ids(generated)
            candidate = {k: group[k] for k in ("task_id", "input", "initial", "goal", "model_sha256")}
            stream = int(canonical_json_sha256([5, task["task_id"], member])[:16], 16) & ((1 << 63) - 1)
            candidate.update(candidate_id=cid, episode_id=cid, member=member, action_id=step.action_id,
                             sampling_seed=stream, generated_ids=ids, input_ids=lm.prefix_ids(task["input"]),
                             decoded=generated, ended_with_eos=True, model_logprobs=[-1.] * len(ids),
                             sampling_logprobs=[-1.] * len(ids), final_state=env.value, termination_reason=stop,
                             step=step.model_dump(), reward=float(success), task_success=success)
            group["candidates"].append(candidate)
            if success:
                group["retained_ids"].append(cid)
        result.append(group)
    return result


def test_selection_reexecutes_deduplicates_and_keeps_all_positive_ids():
    pool = groups()
    sample = prepare_selection(pool, seed=3, train_examples=2)
    assert sample == prepare_selection(pool, seed=3, train_examples=2)
    stats = sample["report"]
    assert stats["ready"] and (stats["sampled"], stats["accepted"], stats["eligible_unique"]) == (12, 8, 4)
    assert stats["accepted_duplicates"] == 4 and stats["acceptance_rate"] == 8 / 12
    assert stats["selected_sha256"] == digest(sample["rows"])
    assert all(r["accepted"] == 2 and r["unique_accepted"] == 1 for r in stats["group_counts"])
    assert len(sample["rows"]) == 2 and len(stats["lineage"]) == 4
    by_id = {c["candidate_id"]: c for g in pool for c in g["candidates"]}
    for row in sample["rows"]:
        assert row["split"] == "TRAIN" and len(row["candidate_ids"]) == 2
        for cid in row["candidate_ids"]:
            assert by_id[cid]["task_success"]
            assert by_id[cid]["generated_ids"] == row["generated_ids"] == lm.target_ids(row["target"])
    insufficient = prepare_selection(pool, seed=3, train_examples=6)
    assert insufficient["rows"] == [] and insufficient["report"]["status"] == "INSUFFICIENT_ELIGIBLE"


@pytest.mark.parametrize(("field", "value"), [
    ("task_success", False), ("decoded", "add -1"), ("input_ids", [lm.BOS, lm.SEP]),
    ("candidate_id", "fake/sample-0"), ("final_state", 900), ("reward", True), ("sampling_seed", 0),
])
def test_corrupt_candidate_fails_before_sft(field, value):
    pool = groups()
    pool[0]["candidates"][0][field] = value
    with pytest.raises(ValueError):
        prepare_selection(pool, seed=0, train_examples=2)


def test_wrong_retention_or_group_metadata_cannot_create_labels():
    pool = groups()
    pool[0]["retained_ids"].append(pool[0]["candidates"][-1]["candidate_id"])
    with pytest.raises(ValueError, match="retained"):
        prepare_selection(pool, seed=0, train_examples=2)
    pool[0]["goal"] = 99
    with pytest.raises(ValueError, match="goal"):
        prepare_selection(pool, seed=0, train_examples=2)
    assert prepare_selection([], seed=1, train_examples=2)["report"]["acceptance_rate"] is None
    empty = prepare_selection(groups(all_fail=True), seed=0, train_examples=2)
    assert empty["rows"] == [] and not empty["report"]["ready"]
    assert empty["report"]["sampled"] == 12 and empty["report"]["acceptance_rate"] == 0.
    pool = groups()
    pool[0]["candidates"][1]["sampling_seed"] = pool[0]["candidates"][0]["sampling_seed"]
    with pytest.raises(ValueError, match="provenance"):
        prepare_selection(pool, seed=1, train_examples=2)


def test_real_sft_updates_and_insufficient_pool_preserve_control(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    dims = {"context_length": 32, "width": 8, "layers": 1, "heads": 1}
    with lm.cpu_session():
        for requested, update, expected_steps, status in (
                (2, True, 2, "UPDATED"), (2, False, 0, "FROZEN_CONTROL"), (6, True, 0, "INSUFFICIENT_ELIGIBLE")):
            directory = tmp_path / status
            directory.mkdir()
            model = lm.new_model(42, dims)
            initial = lm.weights_sha256(model)
            selection = prepare_selection(groups(initial), seed=91, train_examples=requested)
            metrics = fit_selected(model, selection, training=RECIPE, update=update, run_id=status, directory=directory)
            assert metrics["optimizer_steps"] == expected_steps
            assert metrics["actual_training_tokens"] == expected_steps * 2 * 30
            assert metrics["actual_supervised_tokens"] == expected_steps * 2 * 7
            assert (lm.weights_sha256(model) != initial) is bool(expected_steps)
            result = read_json(directory / "fitting.json")
            assert result["status"] == status and len(result["optimizer_step_losses"]) == expected_steps
            assert all(math.isfinite(x) for x in result["optimizer_step_losses"])
            events = read_json(directory / "consumption.json")
            assert events["microbatch_count"] == expected_steps
            for event in events["microbatches"]:
                assert [r["id"] for r in event["rows"]] == selection["report"]["selected_ids"]

        changed = deepcopy(prepare_selection(groups(initial), seed=91, train_examples=2))
        changed["rows"][0]["target"] = "invented"
        with pytest.raises(ValueError, match="bound rows"):
            fit_selected(model, changed, training=RECIPE, update=False, run_id="bad", directory=tmp_path)
        row = changed["rows"][0]
        row["target"] = "add -1" if row["data_type"] == "up" else "add +1"
        row["generated_ids"] = lm.target_ids(row["target"])
        changed["report"]["selected_sha256"] = digest(changed["rows"])
        with pytest.raises(ValueError, match="sampled token"):
            fit_selected(model, changed, training=RECIPE, update=True, run_id="bad", directory=tmp_path)
