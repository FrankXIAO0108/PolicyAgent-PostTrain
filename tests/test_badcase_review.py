from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.badcases.review import export_review, submit_review
from src.badcases.store import CaseStore
from src.harness.evidence_adapter import adapt_source


ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


@pytest.fixture
def reviewed_case(tmp_path):
    source = write(tmp_path / "source.json", {"simulations": [{
        "id": "ep1", "task_id": "1", "reward_info": {"reward": 1},
        "messages": [{"role": "user", "content": "Help."},
                     {"role": "assistant", "content": "Checking.", "tool_calls": [
                         {"id": "c1", "name": "query", "arguments": {}}]},
                     {"role": "tool", "id": "c1", "content": "{}"}]}]})
    lineage = write(tmp_path / "lineage.json", {"usage_role": "DEVELOPMENT", "source_split": "TRAIN"})
    store = CaseStore(tmp_path / "pool.sqlite3", test_mode=True)
    key = store.import_evidence(adapt_source(source, format_name="tau2", lineage_path=lineage))[0]["case_id"]
    packet = tmp_path / "packet"
    export_review(store, key, packet)
    return store, key, packet, source


def completed(packet, *, decision="CONFIRMED", route="MODEL_CORRECTION", approve=False):
    value = json.loads((packet / "review.json").read_text(encoding="utf-8"))
    value.update(actor_type="SIMULATED_HUMAN", reviewer_id="test-simulated-reviewer",
                 reviewed_at="2026-10-03T10:00:00+08:00", decision=decision,
                 attributions=["Model"], step_indices=[1], rationale="Test fixture: text mixed with tool call.",
                 uncertainties="", correct_behavior="Separate user-facing text from the tool call.",
                 handling_route=route, approved_for_correction=approve)
    return value


def test_blank_template_does_not_change_pending_state(reviewed_case):
    store, key, packet, _ = reviewed_case
    with pytest.raises(ValueError):
        submit_review(store, packet / "review.json", packet, expected_revision=0)
    assert store.get_case(key)["review_state"] == "PENDING"
    assert store.review_history(key) == []


def test_confirmed_review_records_history_without_training_release(reviewed_case):
    store, key, packet, _ = reviewed_case
    form = write(packet / "completed.json", completed(packet, approve=True))
    result = submit_review(store, form, packet, expected_revision=0)
    assert result["review_state"] == "AWAITING_CORRECTION"
    assert store.get_case(key)["training_status"] == "BLOCKED"
    assert store.get_case(key)["effect_status"] == "NOT_EVALUATED"
    assert store.review_history(key)[0]["review"]["actor_type"] == "SIMULATED_HUMAN"


def test_old_packet_cannot_overwrite_new_review_and_changes_keep_history(reviewed_case, tmp_path):
    store, key, packet, _ = reviewed_case
    form = write(packet / "first.json", completed(packet))
    submit_review(store, form, packet, expected_revision=0)
    with pytest.raises(ValueError, match="version conflict"):
        submit_review(store, form, packet, expected_revision=0)
    second = tmp_path / "packet2"
    export_review(store, key, second)
    form2 = write(second / "second.json", completed(second, decision="FALSE_POSITIVE", route="CLOSE_NO_ISSUE"))
    submit_review(store, form2, second, expected_revision=1)
    assert store.get_case(key)["review_state"] == "CLOSED_FALSE_POSITIVE"
    assert [r["revision"] for r in store.review_history(key)] == [1, 2]
    assert store.review_history(key)[0]["review"]["decision"] == "CONFIRMED"


@pytest.mark.parametrize("mutation", ["manifest", "snapshot", "context", "binding", "bad_step", "release", "timestamp", "model_actor", "route"])
def test_wrong_or_unsafe_review_is_rejected_without_history(reviewed_case, mutation):
    store, key, packet, _ = reviewed_case
    value = completed(packet)
    if mutation == "manifest":
        manifest = json.loads((packet / "manifest.json").read_text())
        manifest["training_authorization"] = True
        write(packet / "manifest.json", manifest)
    elif mutation in {"snapshot", "context"}:
        target = "case_snapshot.json" if mutation == "snapshot" else "context.json"
        write(packet / target, {"tampered": True})
    elif mutation == "binding":
        value["case_id"] = "another-case"
    elif mutation == "bad_step":
        value["step_indices"] = [999]
    elif mutation == "release":
        value["approved_for_data_release"] = True
    elif mutation == "timestamp":
        value["reviewed_at"] = "2026-10-03T10:00:00"
    elif mutation == "model_actor":
        value["actor_type"] = "MODEL"
    else:
        value["handling_route"] = "CODE_FIX"
    with pytest.raises(ValueError):
        submit_review(store, write(packet / "wrong.json", value), packet, expected_revision=0)
    assert store.review_history(key) == []
    assert store.get_case(key)["review_state"] == "PENDING"


def test_insufficient_evidence_is_not_a_model_failure_or_correction_approval(reviewed_case):
    store, key, packet, _ = reviewed_case
    value = completed(packet, decision="INSUFFICIENT_EVIDENCE", route="NEEDS_MORE_EVIDENCE")
    value["uncertainties"] = "Cannot establish the relevant rule."
    value["attributions"] = []
    result = submit_review(store, write(packet / "uncertain.json", value), packet, expected_revision=0)
    assert result["review_state"] == "EVIDENCE_INSUFFICIENT"
    assert store.get_case(key)["evidence"]["outcome_reward"] == 1


def test_source_change_or_new_finding_invalidates_old_packet(reviewed_case):
    store, key, packet, source = reviewed_case
    form = write(packet / "completed.json", completed(packet))
    write(source, {"simulations": []})
    with pytest.raises(ValueError, match="evidence changed"):
        submit_review(store, form, packet, expected_revision=0)
    assert not store.review_history(key)


def test_simulated_reviewer_cannot_approve_real_development_pool(tmp_path):
    baseline = ROOT / "experiments/20260722_110504_retail_baseline20_trial1_deepseek"
    store = CaseStore(tmp_path / "real.sqlite3")
    key = store.import_evidence(adapt_source(baseline / "task_46/returned_results.json", format_name="tau2"))[0]["case_id"]
    packet = tmp_path / "real_packet"
    export_review(store, key, packet)
    form = write(packet / "simulated.json", completed(packet))
    with pytest.raises(ValueError, match="test pool"):
        submit_review(store, form, packet, expected_revision=0)
    with pytest.raises(ValueError, match="simulated"):
        CaseStore(store.path, test_mode=True)


def test_real_export_has_full_trace_context_and_no_completed_review(tmp_path):
    baseline = ROOT / "experiments/20260722_110504_retail_baseline20_trial1_deepseek"
    store = CaseStore(tmp_path / "real.sqlite3")
    key = store.import_evidence(adapt_source(baseline / "task_46/returned_results.json", format_name="tau2"))[0]["case_id"]
    packet = tmp_path / "real_packet"
    export_review(store, key, packet)
    snapshot = json.loads((packet / "case_snapshot.json").read_text(encoding="utf-8"))
    context = json.loads((packet / "context.json").read_text(encoding="utf-8"))
    template = json.loads((packet / "review.json").read_text(encoding="utf-8"))
    assert len(snapshot["evidence"]["messages"]) == 30
    assert context["task_definition"]["id"] == "46" and context["policy"]
    assert template["reviewer_id"] is None and template["decision"] is None
    assert not store.review_history(key)


def test_cli_exports_and_submits_only_a_filled_test_review(reviewed_case, tmp_path, capsys):
    from src.badcases.cli import main

    store, key, _, _ = reviewed_case
    packet = tmp_path / "cli_packet"
    args = ["--db", str(store.path)]
    assert main([*args, "export-review", key, "--output-dir", str(packet)]) == 0
    capsys.readouterr()
    form = write(packet / "complete.json", completed(packet))
    assert main([*args, "submit-review", "--submission", str(form), "--packet-dir", str(packet), "--expected-revision", "0"]) == 0
    capsys.readouterr()
    assert main([*args, "review-history", key]) == 0
    history = json.loads(capsys.readouterr().out)
    assert history[0]["revision"] == 1


def test_concurrent_reviews_have_one_winner_and_one_conflict(reviewed_case):
    from concurrent.futures import ThreadPoolExecutor

    store, key, packet, _ = reviewed_case
    forms = []
    for reviewer in ("simulated-a", "simulated-b"):
        value = completed(packet)
        value["reviewer_id"] = reviewer
        forms.append(write(packet / f"{reviewer}.json", value))

    def submit(path):
        try:
            return submit_review(store, path, packet, expected_revision=0)
        except ValueError as error:
            return str(error)

    with ThreadPoolExecutor(max_workers=2) as executor:
        result = list(executor.map(submit, forms))
    assert sum(isinstance(r, dict) for r in result) == 1
    assert any("version conflict" in r for r in result if isinstance(r, str))
    assert len(store.review_history(key)) == 1


def test_new_automatic_finding_requires_fresh_review_packet(reviewed_case):
    from src.harness.contracts import CandidateFinding, EpisodeEvidence

    store, key, packet, _ = reviewed_case
    evidence = EpisodeEvidence.model_validate(store.get_case(key)["evidence"])
    changed = evidence.model_copy(update={"findings": [*evidence.findings,
                      CandidateFinding(code="ADDITIONAL_REVIEW_TRIGGER", detail="Test-only new diagnostic")]})
    store.import_evidence([changed])
    form = write(packet / "completed.json", completed(packet))
    with pytest.raises(ValueError, match="evidence changed"):
        submit_review(store, form, packet, expected_revision=0)
    assert not store.review_history(key)


def test_lineage_uncertainty_blocks_correction_but_not_issue_review(reviewed_case):
    from src.harness.contracts import CandidateFinding, EpisodeEvidence

    store, key, packet, _ = reviewed_case
    evidence = EpisodeEvidence.model_validate(store.get_case(key)["evidence"])
    store.import_evidence([evidence.model_copy(update={"findings": [*evidence.findings,
         CandidateFinding(code="LINEAGE_CONFIG_HASH_MISMATCH", detail="Test-only unresolved source binding")]})])
    fresh = packet.parent / "lineage_packet"
    export_review(store, key, fresh)
    approving = write(fresh / "approve.json", completed(fresh, approve=True))
    with pytest.raises(ValueError, match="source lineage"):
        submit_review(store, approving, fresh, expected_revision=0)
    nonapproving = write(fresh / "confirm.json", completed(fresh, approve=False))
    assert submit_review(store, nonapproving, fresh, expected_revision=0)["review_state"] == "CONFIRMED"
    assert store.get_case(key)["training_status"] == "BLOCKED"


def test_packet_and_submission_cannot_be_rebound_to_another_case(reviewed_case):
    store, key, packet, _ = reviewed_case
    manifest = json.loads((packet / "manifest.json").read_text())
    manifest["review_scope_sha256"] = "0" * 64
    write(packet / "manifest.json", manifest)
    value = completed(packet)
    value["review_scope_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="unregistered|manifest changed"):
        submit_review(store, write(packet / "rebound.json", value), packet, expected_revision=0)
    assert not store.review_history(key)
