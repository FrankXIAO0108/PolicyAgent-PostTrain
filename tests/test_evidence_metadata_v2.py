"""Explicit native metadata projection; fixtures do not approve or import cases."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from evaluation import evidence_adapter as adapter


ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "output/aftersales_dev_20261003_v1"


def native_record(**overrides):
    return {"schema_version": "aftersales-episode-v1", "run_id": "run-native",
            "episode_id": "episode-native", "task_id": "extension:example", "model": "test-model",
            "variant": "baseline", "guard_mode": "OFF", "messages": [], "events": [], **overrides}


def resolve(record, manifest=None, index=0):
    return adapter.resolve_episode_metadata(record, manifest or {}, source_sha256="a" * 64,
                                            record_index=index)


def test_native_v2_preserves_real_baseline_and_legacy_default(tmp_path):
    source = REAL / "changed_items.baseline.json"
    before = source.read_bytes()
    record = json.loads(before)
    kwargs = dict(format_name="stateful", task_id=record["task_id"], manifest_path=REAL / "manifest.json",
                  lineage_path=REAL / "lineage.json", include_controls=True)
    legacy = adapter.adapt_source(source, **kwargs)[0]
    explicit_legacy = adapter.adapt_source(source, metadata_version="legacy-v1", **kwargs)[0]
    current = adapter.adapt_source(source, metadata_version="native-v2", **kwargs)[0]
    assert legacy.model_dump() == explicit_legacy.model_dump()
    assert legacy.case_id == explicit_legacy.case_id
    assert legacy.guard_mode == "ENFORCE" and legacy.versions["model"] == "UNKNOWN"
    assert current.guard_mode == record["guard_mode"] == "OFF"
    assert current.versions["model"] == record["model"] == "offline-probe"
    assert current.run_id == record["run_id"] and current.episode_id == record["episode_id"]
    assert current.identity_origin == "NATIVE" and current.versions["metadata_version"] == "native-v2"
    assert source.read_bytes() == before
    assert hashlib.sha256(before).hexdigest().upper() == current.source_refs[0].sha256


@pytest.mark.parametrize("variant,guard", [("baseline", "OFF"), ("controlled", "ENFORCE")])
def test_native_variant_and_guard_are_preserved(variant, guard):
    record = native_record(variant=variant, guard_mode=guard)
    original = deepcopy(record)
    metadata = resolve(record)
    assert metadata["guard_mode"] == guard and metadata["model"] == "test-model"
    assert metadata["identity_origin"] == "NATIVE"
    assert metadata["metadata_version"] == "native-v2"
    assert record == original


def test_real_controlled_session_id_is_not_an_episode_alias():
    source = REAL / "changed_items.controlled.json"
    record = json.loads(source.read_text(encoding="utf-8-sig"))
    assert record["session_id"] != record["episode_id"]
    row = adapter.adapt_source(source, format_name="stateful", task_id=record["task_id"],
                               manifest_path=REAL / "manifest.json", lineage_path=REAL / "lineage.json",
                               include_controls=True, metadata_version="native-v2")[0]
    assert row.episode_id == record["episode_id"]
    assert row.run_id == record["run_id"] and row.guard_mode == "ENFORCE"
    assert row.identity_origin == "NATIVE"


def test_session_and_episode_id_namespaces_are_independent():
    record = native_record(session_id="different-session-uuid", id="local-record-id")
    result = resolve(record, {"episode_id": "episode-native"})
    assert result["episode_id"] == "episode-native" and result["identity_origin"] == "NATIVE"
    with pytest.raises(ValueError, match="episode_id conflict"):
        resolve(record, {"episode_id": "another-episode"})


def test_session_only_id_is_a_derived_occurrence_not_a_native_episode():
    record = {"run_id": "run", "session_id": "session"}
    first, second = resolve(record, index=0), resolve(record, index=1)
    assert first["episode_id"] != second["episode_id"]
    assert first["identity_origin"] == second["identity_origin"] == "DERIVED"


@pytest.mark.parametrize("manifest", [
    {"run_id": "other"}, {"episode_id": "other"}, {"task_id": "other"},
    {"task_ids": ["other"]}, {"agent": {"model": "other"}}, {"model": "other"},
    {"guard_mode": "ENFORCE"}, {"variant": "controlled"},
])
def test_manifest_conflicts_are_rejected(manifest):
    with pytest.raises(ValueError, match="conflict|scope"):
        resolve(native_record(), manifest)


@pytest.mark.parametrize("variant,guard", [("baseline", "ENFORCE"), ("controlled", "OFF")])
def test_source_guard_cannot_contradict_known_schema_variant(variant, guard):
    with pytest.raises(ValueError, match="guard|variant"):
        resolve(native_record(variant=variant, guard_mode=guard))


def test_absent_fields_stay_unknown_instead_of_guessed_from_format():
    record = {"schema_version": "aftersales-episode-v1", "variant": "controlled"}
    metadata = resolve(record)
    assert metadata["model"] == metadata["guard_mode"] == metadata["task_id"] == "UNKNOWN"
    assert metadata["identity_origin"] == "DERIVED"


def test_derived_occurrences_are_stable_but_do_not_merge_identical_rows():
    record = {"task_id": "44", "messages": []}
    first, second = resolve(record, index=0), resolve(record, index=1)
    assert first == resolve(record, index=0)
    assert first["run_id"] == second["run_id"]
    assert first["episode_id"] != second["episode_id"]
    assert first["identity_origin"] == second["identity_origin"] == "DERIVED"


def test_native_metadata_projects_identical_rollout_rows_as_distinct_occurrences(tmp_path):
    record = {"schema_version": "retail-agentic-rollout-v2", "task_id": "44", "messages": [],
              "reward": {"reward": 0}}
    source = tmp_path / "rollouts.jsonl"
    source.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
    rows = adapter.adapt_source(source, format_name="rollout", metadata_version="native-v2")
    assert len(rows) == 2 and rows[0].case_id != rows[1].case_id
    assert rows[0].record_sha256 == rows[1].record_sha256
    assert all(row.guard_mode == "UNKNOWN" and row.versions["model"] == "UNKNOWN" for row in rows)


def test_known_manifest_facts_are_used_without_changing_inputs():
    record = {"episode_id": "native-episode", "task_id": "44"}
    manifest = {"run_id": "native-run", "task_ids": ["44", "45"],
                "agent": {"model": "approved-model"}, "guard_mode": "AUDIT"}
    before = deepcopy(manifest)
    result = resolve(record, manifest)
    assert result["run_id"] == "native-run" and result["episode_id"] == "native-episode"
    assert result["model"] == "approved-model" and result["guard_mode"] == "AUDIT"
    assert manifest == before and record == {"episode_id": "native-episode", "task_id": "44"}


def test_variant_without_guard_does_not_create_permission_metadata(tmp_path):
    source = tmp_path / "state.json"
    record = native_record()
    del record["guard_mode"]
    source.write_text(json.dumps(record), encoding="utf-8")
    row = adapter.adapt_source(source, format_name="stateful", task_id=record["task_id"],
                               include_controls=True, metadata_version="native-v2")[0]
    assert row.guard_mode == "UNKNOWN"


def test_explicit_native_metadata_is_checked_before_candidate_filter(tmp_path):
    source = tmp_path / "clean.json"
    source.write_text(json.dumps(native_record()), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"agent": {"model": "different"}}), encoding="utf-8")
    # No findings would otherwise cause an early return before provenance checks.
    with pytest.raises(ValueError, match="conflict"):
        adapter.adapt_source(source, format_name="stateful", task_id="extension:example",
                             manifest_path=manifest, metadata_version="native-v2")


def test_unknown_mapping_version_is_rejected_before_source_read(tmp_path):
    with pytest.raises(ValueError, match="metadata_version"):
        adapter.adapt_source(tmp_path / "absent", format_name="stateful", metadata_version="typo")


@pytest.mark.parametrize("digest,index", [("not-a-hash", 0), ("a" * 64, -1), ("a" * 64, True)])
def test_derived_metadata_requires_valid_source_locator(digest, index):
    with pytest.raises(ValueError):
        adapter.resolve_episode_metadata({}, {}, source_sha256=digest, record_index=index)
