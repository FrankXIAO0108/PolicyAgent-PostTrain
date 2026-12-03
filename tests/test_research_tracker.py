import json
from copy import deepcopy
from unittest.mock import patch

import pytest

from research_infra.analysis import compare, export_table, register_paper
from research_infra.tracker import Run, history, read_run, save_json, validate_config


SOURCE = {"project_commit": "a" * 40, "source_sha256": {"fixture.py": "f" * 64}}


def spec(variant, seed):
    return {"study": "test", "hypothesis": "Compare a single component.", "variant": variant,
            "seed": seed, "kind": "prompt", "factors": ["prompt.component"],
            "settings": dict(model="mock:v1", dataset="v1", prompt={"component": variant, "base": "v1"},
                             reward="terminal-v1", training="none", evaluation="v1", environment="mock",
                             tools=["add"], sampling={"temperature": 0}, task_ids=["t1"])}


def run_one(root, config, value=0, *, tokens=None):
    with Run(root, config, command=["python", "-m", "example"], binding=SOURCE) as run:
        save_json(run.path / "trace.json", {"task_id": "t1", "score": value})
        run.finish({"success": value, "tokens": tokens}, ["trace.json"], cost_usd=0)
    return run


def test_read_isolation_and_binding(tmp_path):
    a = run_one(tmp_path, spec("a", 1))
    b = run_one(tmp_path, spec("a", 1))
    assert a.path != b.path and len(history(tmp_path, status="COMPLETED")) == 2
    with pytest.raises(FileExistsError):
        a.finish({"success": 1}, ["trace.json"])
    (a.path / "trace.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        read_run(a.path)
    assert read_run(b.path)["result"]["metrics"]["success"] == 0


def test_pending_failed_and_path_escape(tmp_path):
    run = Run(tmp_path, spec("b", 1), command=["example"], binding=SOURCE)
    assert read_run(run.path)["status"] == "STARTED"
    with pytest.raises(ValueError, match="inside"):
        with run:
            run.finish({"value": 0}, ["../outside"])
    assert read_run(run.path)["result"]["error_type"] == "ValueError"
    with pytest.raises(RuntimeError, match="without a result"):
        with Run(tmp_path, spec("b", 2), command=["example"], binding=SOURCE):
            pass


def test_paired_statistics_export_and_missing(tmp_path):
    ids = [run_one(tmp_path, spec(v, s), value).run_id for v, s, value in
           [("a", 1, 0), ("a", 2, 1), ("b", 2, 1), ("b", 1, 1)]]
    report = compare(tmp_path, ids)
    rows = {(r["variant"], r["metric"]): r for r in report["statistics"]}
    assert rows["a", "success"]["mean"] == .5
    assert rows["a", "success"]["sample_sd"] == pytest.approx(2 ** -.5)
    assert rows["a", "tokens"]["n"] == 0 and rows["a", "tokens"]["mean"] is None
    assert rows["b", "success"]["sample_sd"] == 0
    export_table(report, tmp_path / "comparison")
    assert (tmp_path / "comparison/comparison.csv").read_text().splitlines()[0].endswith("measured_seeds,paired_seeds,paired_mean")
    assert rows["b", "success"]["paired_seeds"] == [1, 2]
    assert len(json.loads((tmp_path / "comparison/comparison.json").read_text())["runs"]) == 4
    assert ids[0] in (tmp_path / "comparison/comparison.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        export_table(report, tmp_path / "comparison")
    with pytest.raises(ValueError, match="Unpaired"):
        compare(tmp_path, ids[:3])
    mismatch = spec("c", 1)
    mismatch["settings"]["prompt"]["base"] = "other"
    with pytest.raises(ValueError, match="controlled"):
        compare(tmp_path, [ids[0], run_one(tmp_path, mismatch).run_id])
    with pytest.raises(ValueError, match="twice"):
        compare(tmp_path, [ids[0], run_one(tmp_path, spec("a", 1)).run_id])
    partial = [run_one(tmp_path, spec(v, s), tokens=n).run_id for v, s, n in
               [("a", 1, 4), ("a", 2, None), ("b", 1, 7), ("b", 2, 9)]]
    stats = [r for r in compare(tmp_path, partial)["statistics"] if r["metric"] == "tokens"]
    assert [(r["measured_seeds"], r["paired_seeds"], r["mean"], r["paired_mean"]) for r in stats] == [
        ([1], [1], 4, 4), ([1, 2], [1], 8, 7)]


def test_no_credentials_and_factor_overlap():
    c = spec("a", 1)
    c["settings"]["sampling"]["authorization"] = "private"
    with pytest.raises(ValueError, match="Credential"):
        validate_config(c)
    c = spec("a", 1)
    c["factors"].append("prompt")
    with pytest.raises(ValueError, match="Overlapping"):
        validate_config(c)


def test_result_integrity_and_reserved_namespace(tmp_path):
    run = run_one(tmp_path, spec("a", 1))
    path = run.path / "result.json"
    raw = json.loads(path.read_text())
    raw["metrics"]["success"] = 2
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="digest"):
        read_run(run.path)
    with pytest.raises(ValueError, match="metric"):
        with Run(tmp_path, spec("b", 1), command=["example"], binding=SOURCE) as run:
            save_json(run.path / "a.json", {})
            run.finish({"run.cost_usd": 3}, ["a.json"])


def test_paper_evidence(tmp_path):
    run = run_one(tmp_path / "runs", spec("test", 1), 1, tokens=8)
    record = dict(title="Test fixture", url="https://example.org/fixture", method="fixture",
                  original_hypothesis="X", original_setting="Y", original_reported_results=["Published claim"],
                  reproduction_configuration={"scope": "test"}, differences=["simulated"],
                  reproduction_results=[{"run_id": run.run_id, "metric": "success"}],
                  our_extensions=[{"run_id": run.run_id, "metric": "tokens"}],
                  unverified_claims=["external validity"], our_conclusions=["Observed one success"])
    with patch("research_infra.analysis.read_run", wraps=read_run) as read:
        path = register_paper(tmp_path / "papers", record, tmp_path / "runs")
        read.assert_called_once_with(run.path)
    stored = json.loads(path.read_text())
    assert stored["evidence"][run.run_id]["metrics"]["success"] == 1
    invalid = deepcopy(record)
    invalid["reproduction_results"] = invalid["our_extensions"] = []
    with pytest.raises(ValueError, match="require local"):
        register_paper(tmp_path / "papers", invalid, tmp_path / "runs")
    invalid["reproduction_results"] = record["reproduction_results"]
    invalid["our_extensions"] = [{"run_id": run.run_id, "metric": "unknown"}]
    with pytest.raises(ValueError, match="measured"):
        register_paper(tmp_path / "papers", invalid, tmp_path / "runs")
