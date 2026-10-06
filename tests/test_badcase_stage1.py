from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.badcases.store import CaseStore
from src.harness.evidence_adapter import adapt_source


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "experiments/20260722_110504_retail_baseline20_trial1_deepseek"


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def simulation(episode="ep1", task="46", reward=1):
    return {"id": episode, "task_id": task, "termination_reason": "user_stop",
            "reward_info": {"reward": reward},
            "messages": [{"role": "user", "content": "Please check."},
                         {"role": "assistant", "content": "Checking now.", "tool_calls": [
                             {"id": "c1", "name": "get_order_details", "arguments": {"order_id": "o1"}}]},
                         {"role": "tool", "id": "c1", "content": "{}"}]}


@pytest.fixture
def inputs(tmp_path):
    source = write(tmp_path / "raw.json", {"info": {"agent_info": {"llm": "test-model"}},
                                          "simulations": [simulation()]})
    manifest = write(tmp_path / "manifest.json", {"run_id": "r1", "agent": {"model": "test-model"}})
    return source, manifest


def test_real_success_with_protocol_findings_is_pending():
    rows = adapt_source(BASELINE / "task_46/returned_results.json", format_name="tau2",
                        manifest_path=BASELINE / "run_manifest.json",
                        lineage_path=ROOT / "configs/baseline_20_tasks.json")
    assert len(rows) == 1
    row = rows[0]
    assert row.task_id == "46" and row.episode_id == "dc0dd152-0150-491f-9e1b-bc095acefb21"
    assert row.outcome_reward == 1 and len(row.messages) == 30
    assert row.usage_role == "DEVELOPMENT" and row.source_split == "TRAIN"
    assert [f.step_indices[0] for f in row.findings if f.code == "TEXT_TOOL_MIX"] == [4, 6, 8, 14, 18, 20]
    assert [f.step_indices[0] for f in row.findings if f.code == "MULTIPLE_TOOL_CALLS"] == [8]
    assert row.model_view is None  # Complete trajectory is not the exact model request.


def test_import_is_idempotent_even_after_source_copy(tmp_path, inputs):
    source, manifest = inputs
    store = CaseStore(tmp_path / "pool.sqlite3")
    first = store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    second = store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    copied = tmp_path / "copy.json"
    shutil.copyfile(source, copied)
    third = store.import_evidence(adapt_source(copied, format_name="tau2", manifest_path=manifest))
    assert first[0]["created"] and not second[0]["created"] and not third[0]["created"]
    cases = store.list_cases()
    assert len(cases) == 1 and cases[0]["occurrence_count"] == 1
    detail = store.get_case(first[0]["case_id"])
    assert detail["review_state"] == "PENDING"
    assert detail["training_status"] == "BLOCKED"
    assert detail["human_conclusion"] is None
    assert len(detail["source_locations"]) >= 2


def test_same_task_multiple_episodes_and_clusters_preserve_frequency(tmp_path, inputs):
    source, manifest = inputs
    write(source, {"simulations": [simulation("ep1"), simulation("ep2")]})
    store = CaseStore(tmp_path / "pool.sqlite3")
    rows = store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    assert len(rows) == 2 and rows[0]["case_id"] != rows[1]["case_id"]
    cases = store.list_cases(task_id="46")
    assert len(cases) == 2 and cases[0]["cluster_id"] == cases[1]["cluster_id"]
    assert len(store.list_cases(reason="TEXT_TOOL_MIX", model="test-model")) == 2
    assert store.cluster_counts()[0]["occurrences"] == 2


def test_source_mutation_and_lineage_relabel_are_rejected(tmp_path, inputs):
    source, manifest = inputs
    store = CaseStore(tmp_path / "pool.sqlite3")
    store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    changed = simulation()
    changed["messages"][0]["content"] = "Different instruction"
    write(source, {"simulations": [changed]})
    with pytest.raises(ValueError, match="changed|conflict"):
        store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    assert len(store.list_cases()) == 1


def test_holdout_is_rejected_before_reading_raw(tmp_path):
    lineage = write(tmp_path / "holdout.json", {"usage_role": "FINAL_HOLDOUT", "task_ids": ["46"]})
    with pytest.raises(ValueError, match="holdout"):
        adapt_source(tmp_path / "nonexistent.json", format_name="tau2", lineage_path=lineage)


def test_unknown_lineage_stays_unknown(inputs):
    source, manifest = inputs
    row = adapt_source(source, format_name="tau2", manifest_path=manifest)[0]
    assert row.usage_role == "UNKNOWN" and row.source_split == "UNKNOWN"


def test_success_controls_are_optional_and_never_gold(tmp_path):
    row = simulation()
    row["messages"][1]["content"] = ""
    source = write(tmp_path / "good.json", {"simulations": [row]})
    assert adapt_source(source, format_name="tau2") == []
    evidence = adapt_source(source, format_name="tau2", include_controls=True)[0]
    assert evidence.findings[0].code == "SUCCESS_CONTROL"
    store = CaseStore(tmp_path / "pool.sqlite3")
    key = store.import_evidence([evidence])[0]["case_id"]
    assert store.get_case(key)["training_status"] == "BLOCKED"


def test_duplicate_episode_in_source_fails_not_silently_overwrites(tmp_path):
    source = write(tmp_path / "duplicate.json", {"simulations": [simulation(), simulation()]})
    with pytest.raises(ValueError, match="Duplicate"):
        adapt_source(source, format_name="tau2")


@pytest.mark.parametrize("kind", ["duplicate", "wrong", "missing"])
def test_tool_binding_anomalies_are_candidates_not_model_verdict(tmp_path, kind):
    row = simulation()
    row["messages"][1]["content"] = ""
    if kind == "duplicate":
        row["messages"].append(dict(row["messages"][-1]))
    elif kind == "wrong":
        row["messages"][-1]["id"] = "other"
    else:
        row["messages"].pop()
    source = write(tmp_path / "tools.json", {"simulations": [row]})
    evidence = adapt_source(source, format_name="tau2")[0]
    assert any(f.code in {"TOOL_RESULT_UNBOUND", "TOOL_RESULT_MISSING"} for f in evidence.findings)
    assert all(f.proposed_attribution == "UNDETERMINED" for f in evidence.findings)


def test_stateful_adapter_preserves_proposal_and_control_views():
    source = ROOT / "output/stateful_retail_demo_20260929_v2/state_and_trace.json"
    rows = adapt_source(source, format_name="stateful", task_id="DEMO_PENDING_CANCEL",
                        include_controls=True,
                        manifest_path=source.parent / "manifest.json")
    assert rows[0].controller_events and rows[0].business_state["plans"]
    assert rows[0].guard_mode == "ENFORCE"
    assert rows[0].outcome_reward is None


def test_jsonl_rollouts_missing_provenance_are_preserved_with_derived_ids(tmp_path):
    row = {"schema_version": "retail-agentic-rollout-v2", "task_id": "44", "messages": [],
           "reward": {"reward": 0}, "completion": {"stop_reason": "MODEL_EOS_BEFORE_USER_STOP"}}
    source = tmp_path / "rollouts.jsonl"
    source.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    evidence = adapt_source(source, format_name="rollout")
    assert len(evidence) == 2 and evidence[0].episode_id != evidence[1].episode_id
    assert evidence[0].training_binding["group_id"] is None
    assert evidence[0].guard_mode == "UNKNOWN"  # Historical mode cannot be invented from a schema name.
    assert evidence[0].identity_origin == "DERIVED"


def test_sql_filters_do_not_interpret_user_input(tmp_path, inputs):
    source, manifest = inputs
    store = CaseStore(tmp_path / "pool.sqlite3")
    store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    assert store.list_cases(task_id="46' OR 1=1 --") == []


def test_import_batch_rolls_back_if_later_episode_conflicts(tmp_path, inputs):
    source, manifest = inputs
    store = CaseStore(tmp_path / "pool.sqlite3")
    store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    different = simulation("ep1")
    different["messages"][0]["content"] = "Changed"
    another = write(tmp_path / "batch.json", {"simulations": [simulation("ep2"), different]})
    with pytest.raises(ValueError, match="conflict"):
        store.import_evidence(adapt_source(another, format_name="tau2", manifest_path=manifest))
    assert len(store.list_cases()) == 1


def test_adapted_evidence_cannot_be_swapped_or_mutated(tmp_path, inputs):
    source, manifest = inputs
    row = adapt_source(source, format_name="tau2", manifest_path=manifest)[0]
    altered = row.model_dump(mode="json")
    altered["messages"][0]["content"] = "Tampered view"
    with pytest.raises(ValueError, match="Message view"):
        type(row).model_validate(altered)
    write(source, {"simulations": [simulation("different")]})
    with pytest.raises(ValueError, match="changed"):
        CaseStore(tmp_path / "pool.sqlite3").import_evidence([row])


def test_training_relabel_cannot_replace_unknown_origin(tmp_path, inputs):
    source, manifest = inputs
    store = CaseStore(tmp_path / "pool.sqlite3")
    store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    lineage = write(tmp_path / "new-split.json", {"usage_role": "TRAIN", "source_split": "TRAIN"})
    with pytest.raises(ValueError, match="lineage conflict"):
        store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest, lineage_path=lineage))


def test_staged_scalar_does_not_become_terminal_success(tmp_path):
    source = tmp_path / "staged.jsonl"
    source.write_text(json.dumps({"task_id": "44", "messages": [],
                                 "reward": {"reward_mode": "staged", "reward": 1}}), encoding="utf-8")
    row = adapt_source(source, format_name="rollout", include_controls=True)[0]
    assert row.outcome_reward is None
    assert row.findings[0].code == "CONTROL_UNSCORED"


def test_sidecar_is_bound_to_tool_calls_not_just_task_and_seed(tmp_path):
    from src.training.replay_binding import canonical_json_sha256

    sidecar = {"task_id": "44", "user_seed": 3, "rollout_stage": "FULL_TASK", "tool_trace": []}
    sidecar["evidence_sha256"] = canonical_json_sha256(sidecar)
    sidepath = tmp_path / "evidence.jsonl"
    sidepath.write_text(json.dumps(sidecar), encoding="utf-8")
    record = {"task_id": "44", "user_seed": 3, "rollout_stage": "FULL_TASK", "reward": {"reward": 0},
              "evidence_sha256": sidecar["evidence_sha256"], "messages": simulation()["messages"]}
    rawpath = tmp_path / "raw.jsonl"
    rawpath.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="tool evidence mismatch"):
        adapt_source(rawpath, format_name="rollout", evidence_path=sidepath)
    record["messages"] = []
    rawpath.write_text(json.dumps(record), encoding="utf-8")
    assert adapt_source(rawpath, format_name="rollout", evidence_path=sidepath)[0].environment_view == sidecar


def test_cli_import_list_show_and_source_verification(tmp_path, inputs, capsys):
    from src.badcases.cli import main

    source, manifest = inputs
    db = tmp_path / "pool.sqlite3"
    args = ["--db", str(db)]
    importing = [*args, "import", "--source", str(source), "--format", "tau2", "--manifest", str(manifest)]
    assert main(importing) == 0
    result = json.loads(capsys.readouterr().out)
    key = result["cases"][0]["case_id"]
    assert result["created"] == 1
    assert main(importing) == 0
    assert json.loads(capsys.readouterr().out)["existing"] == 1
    assert main([*args, "list", "--reason", "TEXT_TOOL_MIX"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
    view = tmp_path / "view.md"
    assert main([*args, "show", key, "--format", "markdown", "--output", str(view)]) == 0
    assert "完整原始轨迹" in view.read_text(encoding="utf-8")
    assert main([*args, "show", key, "--format", "markdown", "--output", str(view)]) == 2
    capsys.readouterr()
    assert main([*args, "check-sources", key]) == 0
    capsys.readouterr()
    write(source, {"simulations": []})
    assert main([*args, "check-sources", key]) == 2


def test_real_case_can_be_stored_without_approving_it(tmp_path):
    source = BASELINE / "task_46/returned_results.json"
    rows = adapt_source(source, format_name="tau2", manifest_path=BASELINE / "run_manifest.json",
                        lineage_path=ROOT / "configs/baseline_20_tasks.json")
    store = CaseStore(tmp_path / "pool.sqlite3")
    result = store.import_evidence(rows)
    case = store.get_case(result[0]["case_id"])
    assert case["evidence"]["outcome_reward"] == 1
    assert case["review_revision"] == 0 and case["human_conclusion"] is None
    assert case["training_status"] == "BLOCKED"


def test_receipt_cannot_be_overwritten_or_make_partial_mutations(tmp_path, inputs, capsys):
    from src.badcases.cli import main

    source, manifest = inputs
    db, receipt = tmp_path / "pool.sqlite3", tmp_path / "admission.json"
    args = ["--db", str(db), "import", "--format", "tau2", "--source", str(source),
            "--manifest", str(manifest), "--receipt", str(receipt)]
    assert main(args) == 0
    original = receipt.read_bytes()
    assert json.loads(original)["result"]["created"] == 1
    assert main(args) == 2
    assert receipt.read_bytes() == original
    assert len(CaseStore(db).list_cases()) == 1


def test_clustering_does_not_drop_different_episode_evidence(tmp_path, inputs):
    source, manifest = inputs
    one, two = simulation("ep1"), simulation("ep2")
    two["messages"][0]["content"] = "Different customer request"
    write(source, {"simulations": [one, two]})
    store = CaseStore(tmp_path / "pool.sqlite3")
    rows = store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    assert store.get_case(rows[0]["case_id"])["cluster_id"] == store.get_case(rows[1]["case_id"])["cluster_id"]
    assert store.get_case(rows[0]["case_id"])["evidence"]["messages"] != store.get_case(rows[1]["case_id"])["evidence"]["messages"]


def test_manifest_holdout_is_rejected_without_opening_raw(tmp_path):
    manifest = write(tmp_path / "final.json", {"usage_role": "FINAL_HOLDOUT"})
    with pytest.raises(ValueError, match="holdout"):
        adapt_source(tmp_path / "missing.json", format_name="tau2", manifest_path=manifest)


def test_wrong_model_manifest_is_not_used_as_provenance(inputs):
    source, manifest = inputs
    write(manifest, {"agent": {"model": "another-model"}})
    with pytest.raises(ValueError, match="model conflicts"):
        adapt_source(source, format_name="tau2", manifest_path=manifest)


def test_embedded_model_approval_does_not_approve_case(tmp_path, inputs):
    source, manifest = inputs
    raw = simulation()
    raw.update(review_state="APPROVED", training_status="RELEASED", reviewer_id="model-generated")
    write(source, {"simulations": [raw]})
    store = CaseStore(tmp_path / "pool.sqlite3")
    result = store.import_evidence(adapt_source(source, format_name="tau2", manifest_path=manifest))
    case = store.get_case(result[0]["case_id"])
    assert case["review_state"] == "PENDING" and case["training_status"] == "BLOCKED"
    assert case["human_conclusion"] is None


def test_concurrent_imports_create_only_one_case(tmp_path, inputs):
    from concurrent.futures import ThreadPoolExecutor

    source, manifest = inputs
    rows = adapt_source(source, format_name="tau2", manifest_path=manifest)
    store = CaseStore(tmp_path / "pool.sqlite3")
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: store.import_evidence(rows), range(2)))
    assert sum(r[0]["created"] for r in results) == 1
    assert len(store.list_cases()) == 1


def test_native_episode_without_run_identity_is_marked_derived(tmp_path):
    source = write(tmp_path / "raw.json", {"simulations": [simulation()]})
    assert adapt_source(source, format_name="tau2")[0].identity_origin == "DERIVED"


def test_historical_lineage_hash_mismatch_is_not_silently_trusted(tmp_path, inputs):
    source, manifest = inputs
    write(manifest, {"run_id": "r1", "baseline_config_sha256": "A" * 64})
    lineage = write(tmp_path / "lineage.json", {"usage_role": "DEVELOPMENT", "source_split": "TRAIN"})
    rows = adapt_source(source, format_name="tau2", manifest_path=manifest, lineage_path=lineage)
    assert any(f.code == "LINEAGE_CONFIG_HASH_MISMATCH" for f in rows[0].findings)
    store = CaseStore(tmp_path / "pool.sqlite3")
    key = store.import_evidence(rows)[0]["case_id"]
    assert store.get_case(key)["training_status"] == "BLOCKED"


@pytest.mark.parametrize("location", ["envelope", "info", "source_data", "info_source_data"])
@pytest.mark.parametrize("marker", [
    {"usage_role": "FINAL_HOLDOUT"}, {"usage_role": " holdout "}, {"final_holdout": True},
])
def test_envelope_holdout_cannot_be_overridden_by_development_lineage(tmp_path, location, marker):
    # Synthetic evidence only: a restriction at any metadata layer wins over false/DEV below it.
    record = simulation("SIMULATED_HOLDOUT")
    record.update(usage_role="DEVELOPMENT", final_holdout=False)
    payload = {"simulations": [record], "usage_role": "DEVELOPMENT", "final_holdout": False}
    if location == "envelope":
        payload.update(marker)
    elif location == "info_source_data":
        payload["info"] = {"source_data": marker}
    else:
        payload[location] = marker
    source = write(tmp_path / "source.json", payload)
    lineage = write(tmp_path / "lineage.json", {"usage_role": "DEVELOPMENT", "source_split": "TRAIN"})
    with pytest.raises(ValueError, match="[Hh]oldout"):
        adapt_source(source, format_name="tau2", lineage_path=lineage)


@pytest.mark.parametrize("origin", ["manifest", "lineage", "record", "stateful", "rollout", "sidecar"])
def test_nested_source_protection_applies_to_every_input(tmp_path, origin):
    marker = {"info": {"source_data": {"final_holdout": True}}}
    record = simulation("SIMULATED_PROTECTED_INPUT")
    payload = {"simulations": [record]}
    kwargs = {"format_name": "tau2"}
    if origin in {"manifest", "lineage"}:
        kwargs[f"{origin}_path"] = write(tmp_path / f"{origin}.json", marker)
    elif origin == "record":
        record.update(marker)
    elif origin in {"stateful", "rollout"}:
        record.update(marker)
        payload = record
        kwargs["format_name"] = origin
        if origin == "stateful":
            kwargs["task_id"] = "46"
    else:
        from src.training.replay_binding import canonical_json_sha256

        sidecar = {"task_id": "46", "tool_trace": [], **marker}
        sidecar["evidence_sha256"] = canonical_json_sha256(sidecar)
        record["evidence_sha256"] = sidecar["evidence_sha256"]
        record["messages"] = []
        payload = record
        kwargs.update(format_name="rollout", evidence_path=write(tmp_path / "sidecar.jsonl", sidecar),
                      include_controls=True)
    source = write(tmp_path / "source.json", payload)
    with pytest.raises(ValueError, match="[Hh]oldout"):
        adapt_source(source, **kwargs)


def test_protected_envelope_is_rejected_before_expanding_simulations(tmp_path):
    source = write(tmp_path / "source.json", {"final_holdout": True, "simulations": "invalid"})
    with pytest.raises(ValueError, match="[Hh]oldout"):
        adapt_source(source, format_name="tau2")


def test_cli_holdout_rejection_creates_neither_pool_nor_receipt(tmp_path):
    from src.badcases.cli import main

    source = write(tmp_path / "source.json", {"final_holdout": True,
                                               "simulations": [simulation("SIMULATED_FINAL")]})
    pool, receipt = tmp_path / "pool.sqlite3", tmp_path / "receipt.json"
    assert main(["--db", str(pool), "import", "--source", str(source), "--format", "tau2",
                 "--receipt", str(receipt)]) == 2
    assert not pool.exists() and not receipt.exists()


def test_development_test_split_and_holdout_words_are_not_final_holdout(tmp_path):
    record = simulation("SIMULATED_DEVELOPMENT_TEST")
    record["messages"][0]["content"] = 'Quoted task text: {"final_holdout": true}'
    source = write(tmp_path / "source.json", {"info": {"usage_role": "DEVELOPMENT"},
                                               "source_data": {"source_split": "TEST", "final_holdout": False},
                                               "simulations": [record]})
    lineage = write(tmp_path / "lineage.json", {"usage_role": "DEVELOPMENT", "source_split": "TEST"})
    row = adapt_source(source, format_name="tau2", lineage_path=lineage)[0]
    assert row.usage_role == "DEVELOPMENT" and row.source_split == "TEST"
