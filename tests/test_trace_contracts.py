"""Trace-sidecar contracts never alter or upgrade source evidence."""
from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from contracts.episode import EvidenceRef
from contracts.trace import (
    TraceBundle, TraceEvent, TraceManifest, TraceRef, resolve_ref, verify_sources,
)


def source(tmp_path, body=b'{"messages":[{"content":"yes"}],"a/b":{"~key":[1,2]}}', name="episode.json"):
    path = tmp_path / name
    path.write_bytes(body)
    return EvidenceRef(path=str(path), sha256=hashlib.sha256(body).hexdigest(), role="RAW")


def manifest(ref, **changes):
    return TraceManifest(source_format="stateful", run_id="run-1", episode_id="episode-1",
                         task_id="task-1", identity_origin="NATIVE", sources=[ref],
                         source_record_sha256="A" * 64, **changes)


def event(ref, seq=0, **changes):
    return TraceEvent(seq=seq, event_id=f"episode-1:{seq}", kind="user_input", origin="USER",
                      visibility="MODEL_PUBLIC", source_refs=[TraceRef(file=ref, pointer="/messages/0")],
                      **changes)


def test_ref_resolves_root_and_rfc6901_keys_without_mutating_file(tmp_path):
    ref = source(tmp_path)
    before = (tmp_path / "episode.json").read_bytes()
    assert resolve_ref(TraceRef(file=ref)) == json.loads(before)
    assert resolve_ref(TraceRef(file=ref, pointer="/a~1b/~0key/1")) == 2
    assert (tmp_path / "episode.json").read_bytes() == before


@pytest.mark.parametrize("pointer", ["messages/0", "#/messages/0", "/bad~", "/bad~2", "/bad~~0"])
def test_ref_rejects_non_pointer_and_invalid_escapes(tmp_path, pointer):
    with pytest.raises(ValidationError):
        TraceRef(file=source(tmp_path), pointer=pointer)


@pytest.mark.parametrize("pointer", [
    "/absent", "/messages/-1", "/messages/-", "/messages/01", "/messages/+0",
    "/messages/1", "/messages/0/content/0", "/messages/false",
])
def test_missing_or_illegal_pointer_is_rejected(tmp_path, pointer):
    with pytest.raises(ValueError):
        resolve_ref(TraceRef(file=source(tmp_path), pointer=pointer))


def test_empty_key_and_escaped_tilde_are_not_reinterpreted(tmp_path):
    ref = source(tmp_path, b'{"":{"~1":"literal-tilde-one"},"01":"object-key"}')
    assert resolve_ref(TraceRef(file=ref, pointer="//~01")) == "literal-tilde-one"
    assert resolve_ref(TraceRef(file=ref, pointer="/01")) == "object-key"


def test_jsonl_selection_uses_physical_lines_and_not_record_index(tmp_path):
    raw = '{"id":0}\n\n{"id":2,"text":"a\u2028b"}\n'.encode()
    ref = source(tmp_path, raw, "episodes.jsonl").model_copy(update={"record_index": 999})
    assert resolve_ref(TraceRef(file=ref, jsonl_line=3, pointer="/id")) == 2
    assert resolve_ref(TraceRef(file=ref, jsonl_line=3, pointer="/text")) == "a\u2028b"
    for line in (2, 4, 100):
        with pytest.raises(ValueError):
            resolve_ref(TraceRef(file=ref, jsonl_line=line))


@pytest.mark.parametrize("line", [0, -1, True, 1.5, "1"])
def test_jsonl_line_must_be_a_positive_integer(tmp_path, line):
    with pytest.raises(ValidationError):
        TraceRef(file=source(tmp_path), jsonl_line=line)


def test_file_tamper_is_rejected_before_parse(tmp_path):
    ref = source(tmp_path)
    (tmp_path / "episode.json").write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        resolve_ref(TraceRef(file=ref, pointer="/messages/0"))


def test_source_reference_membership_includes_hash_role_and_record_index(tmp_path):
    ref = source(tmp_path)
    for changes in ({"sha256": "B" * 64}, {"role": "OTHER"}, {"record_index": 2}):
        other = ref.model_copy(update=changes)
        with pytest.raises(ValidationError, match="manifest.sources"):
            TraceBundle(manifest=manifest(ref), events=[event(other)])


def test_trace_event_ids_sequences_and_causality_are_bound(tmp_path):
    ref = source(tmp_path)
    first = event(ref)
    cases = [
        [event(ref, seq=1)],
        [first, event(ref, seq=2)],
        [first, event(ref, seq=1).model_copy(update={"event_id": first.event_id})],
        [event(ref, caused_by=["missing-event"])],
        [event(ref, caused_by=[first.event_id])],
        [event(ref, caused_by=["episode-1:1"]), event(ref, seq=1)],
    ]
    for events in cases:
        with pytest.raises(ValidationError):
            TraceBundle(manifest=manifest(ref), events=events)
    bundle = TraceBundle(manifest=manifest(ref), events=[first, event(ref, seq=1, caused_by=[first.event_id])])
    assert verify_sources(bundle) is None


def test_unknown_evidence_stays_unreviewed_and_cannot_allow_training(tmp_path):
    ref = source(tmp_path)
    bundle = TraceBundle(manifest=manifest(ref, missing=["state_delta", "model_version"]), events=[])
    assert bundle.manifest.guard_mode == "UNKNOWN"
    assert bundle.manifest.review_status == "NOT_REVIEWED"
    assert bundle.manifest.training_release_allowed is False
    assert "PASS" not in json.dumps(bundle.model_dump(mode="json"))
    for change in ({"training_release_allowed": True}, {"review_status": "APPROVED"}, {"unexpected": 1}):
        with pytest.raises(ValidationError):
            manifest(ref, **change)
    with pytest.raises(ValidationError):
        bundle.manifest.guard_mode = "ENFORCE"
    with pytest.raises(ValidationError):
        TraceRef(file=ref, extra="ignored?")


def test_verify_sources_checks_unused_sources_and_event_pointers(tmp_path):
    ref = source(tmp_path)
    other = source(tmp_path, b'{"unused":true}', "other.json")
    bundle = TraceBundle(manifest=manifest(ref).model_copy(update={"sources": [ref, other]}), events=[event(ref)])
    (tmp_path / "other.json").write_bytes(b'{"unused":false}')
    with pytest.raises(ValueError, match="hash"):
        verify_sources(bundle)
    bad = event(ref).model_copy(update={"source_refs": [TraceRef(file=ref, pointer="/absent")]})
    with pytest.raises(ValueError):
        verify_sources(TraceBundle(manifest=manifest(ref), events=[bad]))


def test_verify_sources_reads_each_file_once_per_verification(tmp_path, monkeypatch):
    from pathlib import Path

    ref = source(tmp_path)
    bundle = TraceBundle(manifest=manifest(ref), events=[event(ref, seq=i) for i in range(20)])
    original = Path.read_bytes
    reads = []

    def tracked(path):
        reads.append(str(path))
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", tracked)
    verify_sources(bundle)
    assert reads == [ref.path]
    verify_sources(bundle)
    assert len(reads) == 2  # No stale global cache may hide later file changes.


def test_many_jsonl_records_decode_source_only_once(tmp_path, monkeypatch):
    from pathlib import Path

    ref = source(tmp_path, b"\n".join(json.dumps({"id": i}).encode() for i in range(20)), "rows.jsonl")
    events = [event(ref, seq=i).model_copy(update={"source_refs": [
        TraceRef(file=ref, jsonl_line=i + 1, pointer="/id"),
    ]}) for i in range(20)]
    bundle = TraceBundle(manifest=manifest(ref), events=events)
    original = Path.read_bytes
    decodes = []

    class CountedBytes(bytes):
        def decode(self, *args, **kwargs):
            decodes.append(True)
            return super().decode(*args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", lambda path: CountedBytes(original(path)))
    verify_sources(bundle)
    assert len(decodes) == 1
