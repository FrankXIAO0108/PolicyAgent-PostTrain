import json

import pytest

from contracts.provenance import ROOT, digest
from research_infra.analysis import compare
from research_infra.rsft_study import DEFAULT_CONFIG, main
from research_infra.tracker import read_json, read_run, save_json, sha256


SOURCE = ROOT / "experiments/20261130_sft_mixture_cpu"


def small_config():
    spec = read_json(DEFAULT_CONFIG)
    spec.update(seeds=[7], rollout_initials=[80, 81, 82], eval_initials=[83],
                candidates_per_prompt=12, train_examples=1, batch_size=1, epochs=1)
    return spec


@pytest.mark.parametrize(("overrides", "error"), [
    ({"temperature": 0}, "Temperature"),
    ({"candidates_per_prompt": 1}, "multi-candidate"),
    ({"rollout_initials": [20]}, "overlap source"),
    ({"eval_initials": [80]}, "across splits"),
])
def test_invalid_study_does_not_start_sampling(tmp_path, overrides, error):
    cfg = tmp_path / "spec.json"
    save_json(cfg, {**small_config(), **overrides})
    with pytest.raises(ValueError, match=error):
        main(["--config", str(cfg), "--source-study", str(SOURCE), "--output", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_shared_real_pool_and_matched_evaluation(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg, output = tmp_path / "cfg.json", tmp_path / "out"
    save_json(cfg, small_config())
    argv = ["--config", str(cfg), "--source-study", str(SOURCE), "--output", str(output)]
    assert main(argv) == 0
    pool = output / "pools/seed-7.jsonl"
    assert len(list(pool.parent.iterdir())) == 1
    groups = [json.loads(line) for line in pool.read_bytes().splitlines()]
    candidates = {c["candidate_id"]: c for g in groups for c in g["candidates"]}
    assert len(groups) == 6 and len(candidates) == 72
    assert len({c["sampling_seed"] for c in candidates.values()}) == 72
    report = read_json(output / "training/report/comparison.json")
    runs_path = output / "training/runs"
    assert report == compare(runs_path, [r["run_id"] for r in report["runs"]])
    binding = report["design"]["controls"]["dataset"]["pools"]["7"]
    assert binding["sha256"] == sha256(pool)
    for entry in report["runs"]:
        path = runs_path / entry["run_id"]
        record = read_run(path)
        selected = read_json(path / "selection.json")
        assert binding["selected_sha256"] == digest(selected["rows"])
        assert selected["report"]["sampled"] == 72
        assert selected["report"]["accepted"] == sum(c["task_success"] for c in candidates.values())
        assert selected["report"]["ready"] and len(selected["rows"]) == 1
        row, = selected["rows"]
        assert row["target"] == candidates[row["id"]]["decoded"] and candidates[row["id"]]["task_success"]
        assert candidates[row["id"]]["generated_ids"] == row["generated_ids"]
        metrics = record["result"]["metrics"]
        update = entry["variant"] == "execution_rsft"
        assert metrics["optimizer_steps"] == int(update)
        assert metrics["actual_supervised_tokens"] == (len(row["generated_ids"]) if update else 0)
        assert ("checkpoint/model.safetensors" in record["result"]["artifacts"]) == update
        assert metrics["after.task_count"] == metrics["before.task_count"] == 2
        fitting = read_json(path / "fitting.json")
        assert (fitting["initial_sha256"] != fitting["final_sha256"]) == update
    with pytest.raises(FileExistsError):
        main(argv)
