import hashlib
import tarfile

import pytest

from research_infra import sft_lm as lm
from research_infra.sft_mixture import DEFAULT_CONFIG, _prepare, main
from research_infra.tracker import read_json, read_run, save_json, sha256
from research_infra.trajectory import check_unique, read_episodes


def small_config():
    spec = read_json(DEFAULT_CONFIG)
    spec.update(seeds=[5], train_initials=[1, 2, 3, 4], eval_initials=[66, 67], size=4)
    spec["training"].update(batch_size=2, epochs=2)
    spec["model"].update(width=8, heads=1)
    return spec


def test_invalid_design_is_rejected_before_output(tmp_path):
    spec = small_config()
    spec["model"]["context_length"] = 30
    assert _prepare(spec)[-1] == (30, 7)
    spec["model"]["context_length"] = 29
    with pytest.raises(ValueError, match="Context limit"):
        _prepare(spec)
    spec = small_config()
    spec["variants"]["same_quota"] = {"up@v1": 10, "down@v1": 10}
    with pytest.raises(ValueError, match="same realized source quotas"):
        _prepare(spec)
    spec = small_config()
    spec["eval_initials"] = [1]
    with pytest.raises(ValueError, match="across splits"):
        _prepare(spec)
    spec = small_config()
    spec["training"]["batch_size"] = 3
    cfg = tmp_path / "bad.json"
    save_json(cfg, spec)
    with pytest.raises(ValueError, match="complete training batches"):
        main(["--config", str(cfg), "--output", str(tmp_path / "study")])
    assert not (tmp_path / "study").exists()


def test_cli_trains_selected_rows_and_scores_reloaded_weights(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg, out = tmp_path / "config.json", tmp_path / "study"
    save_json(cfg, small_config())
    args = ["--config", str(cfg), "--output", str(out)]
    assert main(args) == 0
    assert (out / "input_config.json").read_bytes() == cfg.read_bytes()
    report = read_json(out / "report/comparison.json")
    binding = report["design"]["source"]
    assert sha256(out / "source_snapshot.tar.gz") == binding["source_archive_sha256"]
    with tarfile.open(out / "source_snapshot.tar.gz") as archive:
        assert {m.name: hashlib.sha256(archive.extractfile(m).read()).hexdigest() for m in archive} == binding["source_sha256"]
    assert len(report["runs"]) == 2 and report["design"]["factors"] == ["sampling.weights"]
    starts, ends = set(), set()
    for r in report["runs"]:
        path = out / "runs" / r["run_id"]
        record = read_run(path)
        assert record["status"] == "COMPLETED"
        assert record["manifest"]["source"]["study_config_sha256"] == sha256(cfg)
        assert "checkpoint/model.safetensors" in record["result"]["artifacts"]
        training = read_json(path / "training.json")
        starts.add(training["initial_sha256"])
        ends.add(training["final_sha256"])
        selected = read_json(path / "selected.json")
        counts = training["mixture"]["by_source"]
        expected_up = 2 if r["variant"] == "balanced" else 3
        assert (counts["up@v1"]["sampled"], counts["down@v1"]["sampled"]) == (expected_up, 4 - expected_up)
        assert {row["split"] for row in selected} == {"TRAIN"}
        assert r["values"]["optimizer_steps"] == 4
        assert r["values"]["supervised_tokens"] == sum(lm.token_counts(row)[1] for row in selected) * 2
        assert r["values"]["sequence_tokens"] == sum(lm.token_counts(row)[0] for row in selected) * 2
        assert r["values"]["after.task_count"] == 4
        phases = read_episodes(path / "before.jsonl") + read_episodes(path / "after.jsonl")
        assert len(check_unique(phases)) == 8
        assert {ep.task_id for ep in phases}.isdisjoint(row["task_id"] for row in selected)
        predictions = read_json(path / "after.json")["predictions"]
        with lm.cpu_session():
            loaded = lm.load_checkpoint(path / "checkpoint")
            assert lm.weights_sha256(loaded) == training["final_sha256"]
            assert [lm.predict(loaded, p["prompt"], 8)[0] for p in predictions] == [
                p["generated_ids"] for p in predictions]
        assert sum(p["task_success"] for p in predictions) / len(predictions) == r["values"]["after.task_success_rate"]
    assert len(starts) == 1 and len(ends) == 2 and starts.isdisjoint(ends)
    with pytest.raises(FileExistsError):
        main(args)
