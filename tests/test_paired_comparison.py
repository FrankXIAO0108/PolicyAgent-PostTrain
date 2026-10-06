import json
import hashlib
import shutil

import pytest

from contracts.provenance import ROOT
from evaluation.comparison import compare


@pytest.fixture
def evidence(tmp_path):
    # Frozen development fixture; never read or tune against official final holdout.
    source = ROOT / "output/aftersales_deepseek_live_20261003_v2"
    if not source.exists():
        pytest.skip("Local frozen development fixture unavailable")
    target = tmp_path / "input"
    for variant in ("baseline", "controlled"):
        (target / variant).mkdir(parents=True)
        for name in ("manifest.json", "summary.json", "0.episode.json", "1.episode.json", "0.evaluation.json", "1.evaluation.json"):
            shutil.copyfile(source / variant / name, target / variant / name)
        # Add the new schema fields only to temporary test copies, not historical artifacts.
        summary_path = target / variant / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for i in range(2):
            digest = hashlib.sha256((target / variant / f"{i}.episode.json").read_bytes()).hexdigest()
            evaluation_path = target / variant / f"{i}.evaluation.json"
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
            evaluation["raw_episode_sha256"] = digest
            evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
            summary["results"][i]["raw_episode_sha256"] = digest
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
    return target


def test_frozen_report_keeps_review_and_budget_outcomes_separate(evidence, tmp_path):
    report = compare(evidence, tmp_path / "report")
    assert not report["rescored"] and report["inference_calls_made_by_report"] == 0
    baseline = report["results"]["baseline"]
    assert baseline["terminal_successes"] == 2
    assert baseline["episodes_needing_review"] == 2
    assert baseline["budget_stops"] == 2
    assert baseline["model_calls"] == 16


@pytest.mark.parametrize("field", ["sources_sha256", "model_config", "config_sha256", "checkpoint_binding"])
def test_cross_revision_or_model_results_cannot_be_paired(evidence, tmp_path, field):
    path = evidence / "controlled/manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data[field] = "changed"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Unpaired"):
        compare(evidence, tmp_path / "report")


def test_summary_cannot_replace_raw_evaluation(evidence, tmp_path):
    path = evidence / "baseline/summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["results"][0]["strict_pass"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        compare(evidence, tmp_path / "report")


@pytest.mark.parametrize("field,value", [("model", "different-model"), ("sampling", {"temperature": 1.7})])
def test_raw_conditions_cannot_disagree_with_manifest(evidence, tmp_path, field, value):
    path = evidence / "controlled/0.episode.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw[field] = value
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from manifest"):
        compare(evidence, tmp_path / "report")


def test_raw_trajectory_edits_break_evaluation_binding(evidence, tmp_path):
    path = evidence / "controlled/0.episode.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["messages"][0]["content"] += " changed"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        compare(evidence, tmp_path / "report")


def test_legacy_unbound_requires_explicit_unverified_report(evidence, tmp_path):
    path = evidence / "controlled/0.evaluation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("raw_episode_sha256")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Legacy"):
        compare(evidence, tmp_path / "denied")
    report = compare(evidence, tmp_path / "legacy", allow_legacy_unbound=True)
    assert not report["raw_bindings_verified"]
    assert report["scope"] == "LEGACY_DECLARED_PAIRING_UNVERIFIED"
