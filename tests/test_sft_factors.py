import pytest

from research_infra.sft_factors import DEFAULT_CONFIG, _prepare, _supervision, main, verify_factors
from research_infra.tracker import read_json, save_json


def fixture():
    cfg = read_json(DEFAULT_CONFIG)
    cfg.update(seeds=[3], train_initials=[0, 1], eval_initials=[88, 89], corrupt_initials=[0], alternative_width=16)
    cfg["model"].update(width=8, heads=1)
    cfg["training"].update(epochs=2, batch_size=2)
    return cfg


def test_only_selected_training_targets_change():
    cfg = fixture()
    paired, heldout, lengths = _prepare(cfg)
    clean, _ = _supervision(paired[3], [])
    noisy, audit = _supervision(paired[3], [0])
    assert [r["input"] for r in clean["rows"]] == [r["input"] for r in noisy["rows"]]
    assert [r["task_id"] for r in clean["rows"]] == [r["task_id"] for r in noisy["rows"]]
    assert sum(r["quality"] == 0. for r in noisy["rows"]) == 2
    assert {a["task_id"] for a in audit if a["outcome"] == "GOAL_MISSED"} == {"up-00", "down-00"}
    assert clean["report"]["selected_sha256"] == noisy["report"]["clean_selected_sha256"] != noisy["report"]["selected_sha256"]
    assert lengths == (30, 7) and sorted(x["metadata"]["initial"] for x in heldout) == [88, 88, 89, 89]
    assert all(r["quality"] == 1. for r in paired[3]["rows"])


@pytest.mark.parametrize(("edits", "match"), [
    ({"eval_initials": [1]}, "across splits"),
    ({"corrupt_initials": [88]}, "training initial"),
    ({"alternative_width": 8}, "width"),
    ({"seeds": [True]}, "seeds"),
    ({"training": {"epochs": 1, "learning_rate": .01, "batch_size": 3}}, "batches"),
])
def test_bad_design_rejected_before_output(tmp_path, edits, match):
    path = tmp_path / "config.json"
    save_json(path, {**fixture(), **edits})
    with pytest.raises(ValueError, match=match):
        main(["--config", str(path), "--output", str(tmp_path / "study")])
    assert not (tmp_path / "study").exists()


def test_two_single_factor_studies_and_identical_clean_baseline(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg, output = tmp_path / "config.json", tmp_path / "study"
    save_json(cfg, fixture())
    args = ["--config", str(cfg), "--output", str(output)]
    assert main(args) == 0
    reports = verify_factors(output)
    assert main(["--verify", str(output)]) == 0
    counts = {}
    for kind, factor in (("data_quality", "dataset.flipped_initials"), ("model_size", "model.width")):
        report = reports[kind]
        assert report["design"]["factors"] == [factor]
        for row in report["runs"]:
            m = row["values"]
            counts[row["variant"]] = m["trainable_parameters"]
            assert m["fit_cpu_seconds"] >= 0 and m["checkpoint_weight_bytes"] > 0
            assert (m["optimizer_steps"], m["sequence_tokens"], m["supervised_tokens"]) == (4, 240, 56)
            assert m["before.task_count"] == m["after.task_count"] == 4
            assert m["incorrect_training_labels"] == (2 if row["variant"] == "flipped" else 0)
    assert counts["baseline_width"] == counts["clean"] == counts["flipped"] < counts["larger_width"]
    with pytest.raises(FileExistsError):
        main(args)
    with (output / "input_config.json").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_factors(output)
