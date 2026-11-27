"""Synthetic CPU log writers exercise source/occurrence bindings, never training."""
from copy import deepcopy
import json

import pytest

from contracts.json_io import canonical_json_sha256
from contracts.trace import resolve_ref, verify_sources
from evaluation.trace_projection import project_source, public_model_views, write_projection
from src.training.harness_trace import append_training_trace, capture_generation
from tests.test_trace_projection import rl_records


def append_line(path, row):
    start = path.stat().st_size if path.exists() else 0
    with path.open("ab") as stream:
        stream.write((json.dumps(row) + "\n").encode("utf-8"))
    return path, start, path.stat().st_size, row


@pytest.fixture
def native_logs(tmp_path):
    raw_path, evidence_path, trace_path = [tmp_path / name for name in ("raw.jsonl", "evidence.jsonl", "trace.jsonl")]
    raw, evidence = rl_records()
    for index in range(2):
        # Same content twice is still two independent recorded occurrences.
        raw_ref = append_line(raw_path, raw)
        evidence_ref = append_line(evidence_path, evidence)
        generation = capture_generation(
            generation_batch_index=3, batch_row_index=index, observed_optimizer_step=4,
            prompt_token_ids=[1, 2], completion_token_ids=[5, 20, 99], model_observation_mask=[1, 0, 1],
            trainer_messages=[{"role": "assistant", "content": "SIMULATED native generation"}],
        )
        append_training_trace({"run_id": "SIMULATED-run", "path": trace_path},
            episode_id=f"SIMULATED-episode-{index}", task_id=raw["task_id"], user_seed=raw["user_seed"],
            generation=generation, legacy_records={"raw": raw_ref, "evidence": evidence_ref},
            outcome="REWARD_RECORDED", reward=raw["reward"]["reward"])
    return raw_path, evidence_path, trace_path


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rewrite_trace(path, rows, *, resign=True):
    if resign:
        for row in rows:
            row["trace_sha256"] = canonical_json_sha256({k: v for k, v in row.items() if k != "trace_sha256"})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def project(logs, index=0):
    raw, evidence, trace = logs
    return project_source(raw, record_index=index, evidence_path=evidence, training_trace_path=trace)


def test_same_content_native_occurrences_keep_separate_training_binding(native_logs):
    first, second = project(native_logs), project(native_logs, 1)
    assert first.manifest.source_record_sha256 == second.manifest.source_record_sha256
    assert first.manifest.training_binding["native_episode_id"] == "SIMULATED-episode-0"
    assert second.manifest.training_binding["native_episode_id"] == "SIMULATED-episode-1"
    assert first.manifest.training_binding["batch_row_index"] == 0
    assert second.manifest.training_binding["batch_row_index"] == 1
    assert first.events[0].event_id != second.events[0].event_id
    assert public_model_views(first) == public_model_views(second) == []
    for bundle in (first, second):
        verify_sources(bundle)
        assert bundle.manifest.training_binding["group_id"] is None
        assert bundle.manifest.training_binding["update_id"] is None
        events = [e for e in bundle.events if e.kind == "training_generation"]
        assert len(events) == 1 and events[0].visibility == "RUNTIME_PRIVATE"
        assert resolve_ref(events[0].source_refs[0])["trainer_messages"][0]["content"] == "SIMULATED native generation"


def test_one_raw_occurrence_cannot_borrow_identical_neighbor_trace(native_logs):
    trace = native_logs[2]
    rewrite_trace(trace, [read_rows(trace)[1]])
    with pytest.raises(ValueError, match="occurrence"):
        project(native_logs, 0)


@pytest.mark.parametrize("field", ["sha256", "record_sha256", "byte_length"])
def test_native_raw_row_hash_and_range_cannot_be_redeclared(native_logs, field):
    rows = read_rows(native_logs[2])
    rows[0]["legacy_refs"]["raw"][field] = 1 if field == "byte_length" else "0" * 64
    rewrite_trace(native_logs[2], rows)
    with pytest.raises(ValueError):
        project(native_logs)


def test_trace_and_generation_self_hashes_are_both_required(native_logs):
    trace = native_logs[2]
    rows = read_rows(trace)
    rows[0]["generation"]["completion_token_ids"][0] = 999
    rewrite_trace(trace, rows, resign=False)
    with pytest.raises(ValueError):
        project(native_logs)
    rewrite_trace(trace, rows, resign=True)
    with pytest.raises(ValueError, match="generation"):
        project(native_logs)


@pytest.mark.parametrize("field,value", [("group_id", "FAKE-GROUP"), ("update_id", "FAKE-UPDATE"),
                                         ("batch_row_scope", "REAL_GRPO_GROUP")])
def test_old_external_group_declarations_do_not_become_native_attestation(native_logs, field, value):
    rows = read_rows(native_logs[2])
    rows[0]["training_binding"][field] = value
    rewrite_trace(native_logs[2], rows)
    with pytest.raises(ValueError):
        project(native_logs)


def test_changed_projection_training_binding_is_rechecked_before_write(native_logs, tmp_path):
    bundle = project(native_logs)
    bundle.manifest.training_binding["native_episode_id"] = "FORGED"
    output = tmp_path / "forged"
    with pytest.raises(ValueError, match="training binding"):
        write_projection(bundle, output)
    assert not output.exists()


def test_detaching_trace_source_cannot_keep_native_training_claims(native_logs, tmp_path):
    bundle = project(native_logs)
    value = bundle.model_dump(mode="json")
    value["manifest"]["sources"] = [s for s in value["manifest"]["sources"] if s["role"] != "TRAINER_EVIDENCE"]
    value["events"] = [e for e in value["events"] if e["kind"] not in {"training_generation", "training_binding"}]
    for index, event in enumerate(value["events"]):
        event["seq"] = index
    detached = type(bundle).model_validate(value)
    output = tmp_path / "detached"
    with pytest.raises(ValueError, match="training|evidence"):
        write_projection(detached, output)
    assert not output.exists()


@pytest.mark.parametrize("field,value", [("path", "nonexistent-evidence.jsonl"), ("sha256", "0" * 64),
                                         ("byte_length", 1), ("byte_offset", 999999)])
def test_training_sidecar_environment_ref_is_not_only_unchecked_metadata(native_logs, field, value):
    rows = read_rows(native_logs[2])
    rows[0]["legacy_refs"]["evidence"][field] = value
    rewrite_trace(native_logs[2], rows)
    with pytest.raises(ValueError):
        project(native_logs)


def test_generation_visibility_cannot_be_relabelled_as_public(native_logs):
    bundle = project(native_logs)
    value = deepcopy(bundle.model_dump(mode="json"))
    for event in value["events"]:
        if event["kind"] == "training_generation":
            event["visibility"] = "MODEL_PUBLIC"
    changed = type(bundle).model_validate(value)
    with pytest.raises(ValueError, match="training events"):
        public_model_views(changed)
