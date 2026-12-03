from hashlib import sha256
import json

import pytest

from contracts.provenance import ROOT
from research_infra.analysis import compare
from research_infra.opd_study import DEFAULT_CONFIG, main
from research_infra.tracker import read_json, read_run, save_json


SOURCE = ROOT / "experiments/20261130_sft_mixture_cpu"


def smoke_config():
    config = read_json(DEFAULT_CONFIG)
    config.update(seeds=[7], rollout_initials=[60, 61], eval_initials=[62, 63], steps=2, batch_size=2)
    return config


@pytest.mark.parametrize(("changes", "error"), [
    ({"rollout_initials": [0]}, "overlap source"),
    ({"eval_initials": [23]}, "overlap source"),
    ({"eval_initials": [60]}, "across splits"),
    ({"source_comparison_sha256": "0" * 64}, "hash mismatch"),
    ({"seeds": [999]}, "Missing"),
    ({"teacher_variant": "up_heavy"}, "distinct"),
])
def test_invalid_design_never_starts_training(tmp_path, changes, error):
    cfg = {**smoke_config(), **changes}
    path, output = tmp_path / "config.json", tmp_path / "study"
    save_json(path, cfg)
    with pytest.raises(ValueError, match=error):
        main(["--config", str(path), "--source-study", str(SOURCE), "--output", str(output)])
    assert not output.exists()


def test_cli_on_policy_update_and_frozen_control(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg, out = tmp_path / "config.json", tmp_path / "study"
    save_json(cfg, smoke_config())
    argv = ["--config", str(cfg), "--source-study", str(SOURCE), "--output", str(out)]
    assert main(argv) == 0
    report = read_json(out / "report/comparison.json")
    assert report["design"]["factors"] == ["training.method"]
    assert compare(out / "runs", [r["run_id"] for r in report["runs"]]) == report
    assert (out / "input_config.json").read_bytes() == cfg.read_bytes()
    assert sha256((out / "source_snapshot.tar.gz").read_bytes()).hexdigest() == report["design"]["source"]["source_archive_sha256"]
    starts, teacher_versions = set(), set()
    for r in report["runs"]:
        path = out / "runs" / r["run_id"]
        result = read_run(path)
        training = read_json(path / "training.json")
        starts.add(training["student_initial_sha256"])
        teacher_versions.add(training["teacher_sha256"])
        update = r["variant"] == "on_policy_forward_kl"
        metrics = r["values"]
        assert ("checkpoint/model.safetensors" in result["result"]["artifacts"]) == update
        assert (training["student_initial_sha256"] != training["student_final_sha256"]) == update
        assert metrics["optimizer_steps"] == (2 if update else 0)
        fixed = read_json(path / "fixed_kl.json")
        before = read_json(path / "before.json")["predictions"]
        assert metrics["fixed_kl_token_count"] == fixed["tokens"] == sum(len(p["generated_ids"]) for p in before)
        assert metrics["before.task_count"] == metrics["after.task_count"] == len(before) == 4
        rounds = [json.loads(line) for line in (path / "rounds.jsonl").read_bytes().splitlines()]
        assert [s["step"] for s in rounds] == [1, 2]
        assert rounds[0]["student_before_sha256"] == training["student_initial_sha256"]
        assert rounds[0]["student_after_sha256"] == rounds[1]["student_before_sha256"]
        assert rounds[-1]["student_after_sha256"] == training["student_final_sha256"]
        assert [a["task_id"] for s in rounds for a in s["rollouts"]] == ["up-60", "down-60", "up-61", "down-61"]
        assert not {p["task_id"] for p in before} & {a["task_id"] for s in rounds for a in s["rollouts"]}
        assert metrics["rollout_tokens"] == sum(s["token_count"] for s in rounds)
        if not update:
            assert metrics["before_fixed_kl"] == metrics["after_fixed_kl"]
            assert [p["generated_ids"] for p in before] == [
                p["generated_ids"] for p in read_json(path / "after.json")["predictions"]]
    assert len(starts) == len(teacher_versions) == 1 and starts.isdisjoint(teacher_versions)
    with pytest.raises(FileExistsError):
        main(argv)
