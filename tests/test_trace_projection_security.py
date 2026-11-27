"""Adversarial synthetic evidence; these are not real approvals or datasets."""
from copy import deepcopy
import hashlib

import pytest

from contracts.trace import TraceEvent
from evaluation.trace_projection import project_source, public_model_views, write_projection
from test_trace_projection import goalbench_record, session_record, write


def test_private_messages_cannot_be_relabeled_as_a_model_request(tmp_path):
    raw = session_record()
    raw["final_state"]["messages"] = [{"role": "user", "content": "PRIVATE_CANARY"}]
    bundle = project_source(write(tmp_path / "source.json", raw))
    request = next(e for e in bundle.events if e.kind == "model_request")
    forged_ref = request.source_refs[0].model_copy(update={"pointer": "/final_state/messages"})
    forged = TraceEvent(seq=len(bundle.events), event_id="forged-public", kind="model_request",
                        origin="MODEL", visibility="MODEL_PUBLIC", source_refs=[forged_ref])
    altered = bundle.model_copy(update={"events": [*bundle.events, forged]})
    with pytest.raises(ValueError):
        public_model_views(altered)


def test_selected_record_hash_is_validated_before_read_or_export(tmp_path):
    bundle = project_source(write(tmp_path / "source.json", session_record()))
    altered = bundle.model_copy(update={"manifest": bundle.manifest.model_copy(update={"source_record_sha256": "F" * 64})})
    with pytest.raises(ValueError):
        public_model_views(altered)
    with pytest.raises(ValueError):
        write_projection(altered, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()


def test_explicit_unknown_is_not_upgraded_from_error_false(tmp_path):
    raw = session_record()
    raw["executions"][0]["backend_execution"] = {"execution_state": "UNKNOWN", "native_invoked": True}
    bundle = project_source(write(tmp_path / "source.json", raw))
    result = next(e for e in bundle.events if e.kind == "tool_result")
    assert result.payload["execution_state"] == "UNKNOWN"


def test_request_cannot_mix_messages_and_tools_from_different_calls(tmp_path):
    raw = session_record()
    raw["model_calls"].append(deepcopy(raw["model_calls"][0]))
    bundle = project_source(write(tmp_path / "source.json", raw))
    first = next(e for e in bundle.events if e.kind == "model_request")
    changed = first.model_copy(update={"source_refs": [first.source_refs[0],
        first.source_refs[1].model_copy(update={"pointer": "/model_calls/1/tools"})]})
    altered = bundle.model_copy(update={"events": [changed if e.event_id == first.event_id else e for e in bundle.events]})
    with pytest.raises(ValueError):
        public_model_views(altered)


def test_goalbench_top_level_identity_cannot_disappear_before_manifest_check(tmp_path):
    raw = goalbench_record(2)
    raw.update(run_id="TOP-RUN", episode_id="TOP-EPISODE")
    manifest = write(tmp_path / "manifest.json", {"run_id": "OTHER-RUN"})
    with pytest.raises(ValueError):
        project_source(write(tmp_path / "source.json", raw), manifest_path=manifest)


def test_explicit_wrong_result_id_does_not_gain_a_causal_binding(tmp_path):
    raw = session_record()
    raw["executions"][0]["result"] = deepcopy(raw["executions"][0]["result"])
    raw["executions"][0]["result"]["id"] = "WRONG-CALL"
    bundle = project_source(write(tmp_path / "source.json", raw))
    event = next(e for e in bundle.events if e.kind == "tool_result")
    assert not event.caused_by
    assert event.payload["binding"] == "MISMATCH"
    assert event.payload["call_id"] == "WRONG-CALL"
    assert bundle.manifest.missing


def test_goalbench_inconsistent_model_mirrors_are_not_silently_merged(tmp_path):
    raw = goalbench_record(2)
    raw["trace"][1]["data"]["audit"] = deepcopy(raw["trace"][1]["data"]["audit"])
    raw["trace"][1]["data"]["audit"]["model_calls"][0]["messages"][1]["content"] = "DIFFERENT_REQUEST"
    with pytest.raises(ValueError):
        project_source(write(tmp_path / "source.json", raw))


def test_final_source_recheck_failure_leaves_no_completion_manifest(tmp_path, monkeypatch):
    import evaluation.trace_projection as module
    source = write(tmp_path / "source.json", session_record())
    bundle = project_source(source)
    original = module._verified_record
    count = 0

    def changed_on_final_check(value):
        nonlocal count
        count += 1
        if count == 2:
            source.write_bytes(source.read_bytes() + b" ")
        return original(value)

    monkeypatch.setattr(module, "_verified_record", changed_on_final_check)
    with pytest.raises(ValueError):
        write_projection(bundle, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete/manifest.json").exists()


def test_wrapped_runtime_holdout_cannot_hide_in_goalbench(tmp_path):
    raw = goalbench_record(1)
    raw["runtime"]["usage_role"] = "FINAL_HOLDOUT"
    with pytest.raises(ValueError, match="holdout"):
        project_source(write(tmp_path / "source.json", raw))


def test_tau2_readback_rechecks_outer_holdout_even_when_record_unchanged(tmp_path):
    raw = {"simulations": [{"id": "sim", "task_id": "1", "run_id": "run", "usage_role": "DEVELOPMENT",
                            "messages": [{"role": "user", "content": "Public"}]}]}
    source = write(tmp_path / "source.json", raw)
    bundle = project_source(source)
    raw["usage_role"] = "FINAL_HOLDOUT"
    write(source, raw)
    changed_file = bundle.manifest.sources[0].model_copy(update={"sha256": hashlib.sha256(source.read_bytes()).hexdigest().upper()})
    events = [event.model_copy(update={"source_refs": [ref.model_copy(update={"file": changed_file}) for ref in event.source_refs]})
              for event in bundle.events]
    forged = bundle.model_copy(update={"manifest": bundle.manifest.model_copy(update={"sources": [changed_file]}), "events": events})
    with pytest.raises(ValueError, match="holdout"):
        write_projection(forged, tmp_path / "blocked")
    assert not (tmp_path / "blocked").exists()
