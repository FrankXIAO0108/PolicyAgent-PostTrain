"""Content identity shared by teacher replay producers and release gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from contracts.json_io import canonical_json_sha256 as canonical_json_sha256


REPLAY_SCHEMA_VERSION = "tau2-teacher-correction-replay-v2"
SCRIPTED_REPLAY_SCHEMA_VERSION = "retail-correction-replay-task-manifest-v1"


def source_simulation(
    payload: dict[str, Any], candidate_id: str, task_id: str
) -> dict[str, Any]:
    matches = [
        row for row in payload.get("simulations") or []
        if isinstance(row, dict) and str(row.get("id")) == candidate_id
    ]
    if len(matches) != 1 or str(matches[0].get("task_id")) != task_id:
        raise ValueError("source candidate/task binding must identify one simulation")
    return matches[0]


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _same_hash(actual: str, expected: Any, label: str) -> None:
    if not expected or actual.upper() != str(expected).upper():
        raise ValueError(f"replay {label} hash mismatch or missing binding")


def _bound_json(path_value: Any, digest: Any, label: str) -> dict[str, Any]:
    if not path_value or not digest:
        raise ValueError(f"replay {label} path/hash binding is required")
    path = Path(str(path_value))
    _same_hash(_file_hash(path), digest, label)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"replay {label} must be a JSON object")
    return payload


def _success_flags(value: dict[str, Any], label: str) -> None:
    for key in ("ready", "success"):
        if key in value and value[key] is not True:
            raise ValueError(f"replay {label}.{key} does not indicate success")
    if "status" in value and value["status"] not in {"COMPLETED", "PASSED"}:
        raise ValueError(f"replay {label}.status does not indicate success")
    if "replay_errors" in value and value["replay_errors"] != []:
        raise ValueError(f"replay {label} has replay_errors")


def validate_correction_replay(
    correction: dict[str, Any], *, expected_source_path: Path | None = None,
) -> dict[str, Any]:
    """Check the two existing replay receipt formats against their actual inputs.

    This validates a recorded replay, not human approval or a fresh environment
    execution. Legacy/unbound receipts require a new replay; they are not upgraded
    by inventing bindings. Paths may move, but all referenced content must match.
    """
    try:
        return _validate_correction_replay(correction, expected_source_path)
    except (OSError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"replay evidence is missing or malformed: {error}") from error


def _validate_correction_replay(
    correction: dict[str, Any], expected_source_path: Path | None,
) -> dict[str, Any]:
    source_binding = correction.get("source") or {}
    source_path = Path(str(source_binding.get("path") or ""))
    source = _bound_json(
        source_binding.get("path"), source_binding.get("sha256"), "source",
    )
    source_hash = _file_hash(source_path)
    if expected_source_path is not None:
        _same_hash(_file_hash(expected_source_path), source_hash, "expected source")
    binding = correction.get("replay_manifest") or {}
    replay = _bound_json(binding.get("path"), binding.get("sha256"), "manifest")
    _success_flags(replay, "manifest")
    task_id = str(correction.get("task_id") or "")
    if not task_id or str(replay.get("task_id")) != task_id:
        raise ValueError("replay task binding mismatch")
    messages = correction.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("replay correction messages must be non-empty")
    schema = replay.get("schema_version")
    if schema == REPLAY_SCHEMA_VERSION:
        _validate_teacher_replay(correction, replay, source, task_id, messages)
    elif schema == SCRIPTED_REPLAY_SCHEMA_VERSION:
        _validate_scripted_replay(correction, replay, source, source_hash, task_id, messages)
    else:
        raise ValueError("replay schema version lacks supported bindings; rerun replay")
    return replay


def _validate_teacher_replay(
    correction: dict[str, Any], replay: dict[str, Any], source: dict[str, Any],
    task_id: str, messages: list[dict[str, Any]],
) -> None:
    candidate_id = str(correction.get("candidate_id") or "")
    if not candidate_id or str(replay.get("candidate_id")) != candidate_id:
        raise ValueError("replay candidate binding mismatch")
    row = source_simulation(source, candidate_id, task_id)
    _same_hash(canonical_json_sha256(row), replay.get("source_simulation_sha256"),
               "source simulation")
    _same_hash(canonical_json_sha256(messages), replay.get("corrected_messages_sha256"),
               "messages")
    provenance = correction.get("source_provenance") or {}
    results = _bound_json(provenance.get("task_results_path"),
                          provenance.get("task_results_sha256"), "source results")
    _same_hash(str(provenance.get("task_results_sha256") or ""),
               replay.get("source_results_sha256"), "source results")
    results_row = source_simulation(results, candidate_id, task_id)
    if canonical_json_sha256(results_row) != canonical_json_sha256(row):
        raise ValueError("replay source results simulation mismatch")
    if not str(replay.get("upstream_commit") or "").strip():
        raise ValueError("replay upstream commit binding is required")
    if replay.get("state_preserved") is not True:
        raise ValueError("replay state_preserved must be true")
    for key in ("original_replay", "corrected_replay"):
        result = replay.get(key)
        if not isinstance(result, dict):
            raise ValueError(f"replay {key} result is required")
        _success_flags(result, key)
        if result.get("db_match") is not True or result.get("replay_errors") != []:
            raise ValueError(f"replay {key} failed DB/state or replay_errors checks")
        if "agent_db_hash" in result or "gold_db_hash" in result:
            if not result.get("agent_db_hash") or result.get("agent_db_hash") != result.get("gold_db_hash"):
                raise ValueError(f"replay {key} DB hashes contradict db_match")
    original_hash = replay["original_replay"].get("agent_db_hash")
    corrected_hash = replay["corrected_replay"].get("agent_db_hash")
    if (original_hash or corrected_hash) and original_hash != corrected_hash:
        raise ValueError("replay DB hashes contradict state_preserved")


def _validate_scripted_replay(
    correction: dict[str, Any], replay: dict[str, Any], source: dict[str, Any],
    source_hash: str, task_id: str, messages: list[dict[str, Any]],
) -> None:
    if replay.get("status") != "COMPLETED":
        raise ValueError("scripted replay status must be COMPLETED")
    source_rows = source.get("simulations") or []
    if len(source_rows) != 1 or str(source_rows[0].get("task_id")) != task_id:
        raise ValueError("scripted replay source task binding mismatch")
    _same_hash(source_hash, (replay.get("source") or {}).get("sha256_raw"),
               "scripted source")
    local_paths = (correction.get("replay_evidence") or {}).get("local_artifact_paths") or {}
    spec_binding = replay.get("spec") or {}
    spec_path = local_paths.get("spec_path", spec_binding.get("path"))
    spec = _bound_json(spec_path, spec_binding.get("sha256_raw"), "spec")
    if str(spec.get("task_id")) != task_id:
        raise ValueError("scripted replay spec task binding mismatch")
    _same_hash(source_hash, (spec.get("source") or {}).get("sha256"), "spec source")
    spec_bytes = Path(str(spec_path)).read_bytes()
    if spec_bytes.startswith(b"\xef\xbb\xbf"):
        spec_bytes = spec_bytes[3:]
    spec_lf_hash = hashlib.sha256(spec_bytes.replace(b"\r\n", b"\n")).hexdigest()
    _same_hash(spec_lf_hash, spec_binding.get("sha256_lf"), "spec LF")
    corrected_binding = replay.get("corrected_messages") or {}
    corrected_path = local_paths.get("corrected_messages_path", corrected_binding.get("path"))
    corrected = _bound_json(corrected_path,
                            corrected_binding.get("sha256"), "corrected messages")
    if (str(corrected.get("task_id")) != task_id
            or canonical_json_sha256(corrected.get("messages")) != canonical_json_sha256(messages)):
        raise ValueError("scripted replay corrected messages binding mismatch")
    runtime = replay.get("replay") or {}
    if runtime.get("environment") != "tau2-retail" or not runtime.get("upstream_commit"):
        raise ValueError("scripted replay environment binding is required")
    result = replay.get("result") or {}
    _success_flags(result, "result")
    if (result.get("success") is not True or result.get("reward") != 1.0
            or result.get("replay_seed_matches_spec") is not True):
        raise ValueError("scripted replay result/seed did not pass")
    if (str(result.get("simulation_id")) != str(corrected.get("simulation_id"))
            or corrected.get("seed") != runtime.get("seed")
            or runtime.get("seed") != (spec.get("replay") or {}).get("seed")):
        raise ValueError("scripted replay simulation/seed binding mismatch")
    protocol = replay.get("protocol") or {}
    state = replay.get("state") or {}
    _success_flags(protocol, "protocol")
    _success_flags(state, "state")
    if (protocol.get("tool_result_pairs_ok") is not True
            or protocol.get("mixed_messages") != 0
            or replay.get("tool_result_mismatches") != 0):
        raise ValueError("scripted replay protocol/observation checks failed")
    if replay.get("prefix_user_mismatches") != 0:
        raise ValueError("scripted replay user prefix differs; semantic review required")
    if state.get("corrected_db_match_gold") is not True:
        raise ValueError("scripted replay corrected DB check failed")
    # This schema intentionally permits a repaired final state to differ from
    # the original. Its regenerated message artifact, not the old suffix, is bound.
