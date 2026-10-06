from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.badcases.review import export_review, submit_review
from src.badcases.store import CaseStore
from src.harness.contracts import CandidateFinding
from src.harness.evidence_adapter import adapt_source
from src.harness.lineage_verification import baseline_config_digest, verify_baseline_lineage


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/20260722_110504_retail_baseline20_trial1_deepseek"
CONFIG = ROOT / "configs/baseline_20_tasks.json"
UPSTREAM = Path(r"D:\tau2-bench")


def inputs():
    return adapt_source(BASE / "task_46/returned_results.json", format_name="tau2",
                        manifest_path=BASE / "run_manifest.json", lineage_path=CONFIG)


def test_real_legacy_digest_is_logical_not_whole_file_hash():
    config = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    assert baseline_config_digest(config) == config["baseline_config_sha256"].upper()
    assert not any(f.code == "LINEAGE_CONFIG_HASH_MISMATCH" for f in inputs()[0].findings)


def test_reformat_does_not_change_digest_but_content_and_self_tampering_fail(tmp_path):
    config = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    pretty = json.loads(json.dumps(config, indent=7))
    assert baseline_config_digest(pretty) == baseline_config_digest(config)
    pretty["task_ids"] = ["46"]
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(pretty), encoding="utf-8")
    report = verify_baseline_lineage(BASE / "run_manifest.json", changed, UPSTREAM, "46")
    assert not report["ready"] and not report["checks"]["canonical_digest_matches_manifest"]
    config["baseline_config_sha256"] = "0" * 64
    changed.write_text(json.dumps(config), encoding="utf-8")
    assert not verify_baseline_lineage(BASE / "run_manifest.json", changed, UPSTREAM, "46")["ready"]


def test_verifies_original_corpus_split_and_pinned_upstream():
    report = verify_baseline_lineage(BASE / "run_manifest.json", CONFIG, UPSTREAM, "46")
    assert report["ready"] and all(report["checks"].values())
    assert report["human_review_performed"] is False
    assert report["training_release_authorized"] is False


def test_out_of_scope_task_and_missing_manifest_digest_fail_closed(tmp_path):
    assert not verify_baseline_lineage(BASE / "run_manifest.json", CONFIG, UPSTREAM, "999")["ready"]
    manifest = json.loads((BASE / "run_manifest.json").read_text())
    manifest.pop("baseline_config_sha256")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert not verify_baseline_lineage(path, CONFIG, UPSTREAM, "46")["ready"]


def test_resolves_old_diagnostic_with_audit_history_without_human_approval(tmp_path):
    store = CaseStore(tmp_path / "pool.sqlite3", test_mode=True)
    row = inputs()[0]
    legacy = CandidateFinding(code="LINEAGE_CONFIG_HASH_MISMATCH", detail="SIMULATED_LEGACY_BYTE_HASH_DIAGNOSTIC")
    key = store.import_evidence([row.model_copy(update={"findings": [*row.findings, legacy]})])[0]["case_id"]
    old_packet = tmp_path / "old_packet"
    export_review(store, key, old_packet)
    report = store.verify_lineage(key, UPSTREAM)
    assert report["ready"]
    current = store.get_case(key)
    assert not any(f["code"] == legacy.code for f in current["evidence"]["findings"])
    assert current["resolved_findings"][0]["finding"]["code"] == legacy.code
    assert current["review_revision"] == 0 and current["human_conclusion"] is None
    assert current["training_status"] == "BLOCKED" and store.review_history(key) == []
    assert store.list_cases(reason=legacy.code) == []
    # Reimporting the same historical diagnostic cannot reopen a verified false alarm.
    store.import_evidence([row.model_copy(update={"findings": [*row.findings, legacy]})])
    assert len(store.get_case(key)["resolved_findings"]) == 1
    value = json.loads((old_packet / "review.json").read_text())
    value.update(actor_type="SIMULATED_HUMAN", reviewer_id="TEST_ONLY_NO_ACTUAL_SUBMISSION",
                 reviewed_at="2026-10-03T10:00:00+08:00", decision="CONFIRMED", attributions=["Model"],
                 step_indices=[4], rationale="TEST_ONLY", uncertainties="", correct_behavior="Separate text/tool",
                 handling_route="MODEL_CORRECTION", approved_for_correction=False)
    form = tmp_path / "stale.json"
    form.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="evidence changed"):
        submit_review(store, form, old_packet, expected_revision=0)
    assert store.review_history(key) == []
