"""Offline, source-bound trace projection. Never executes agents or releases data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from contracts.episode import EvidenceRef
from contracts.json_io import canonical_json_sha256
from contracts.trace import TraceBundle, TraceEvent, TraceManifest, TraceRef, resolve_ref, verify_sources
from evaluation.evidence_adapter import _assert_working_pool_scope, _check_tool_binding, resolve_episode_metadata


MAX_SOURCE_BYTES = 128 * 1024 * 1024


def _read(path: Path, role: str, record_index=None):
    path = Path(path).resolve()
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("Trace source exceeds the 128 MiB offline projection limit")
    raw = path.read_bytes()
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("Trace source exceeds the offline projection limit")
    return raw.decode("utf-8-sig"), EvidenceRef(
        path=str(path), sha256=hashlib.sha256(raw).hexdigest(), role=role, record_index=record_index,
    )


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _rows(value, label):
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{label} must be a list of objects")
    return value


def _format(value):
    schema = value.get("schema_version", value.get("schema"))
    if schema == "aftersales-episode-v1":
        return "session"
    if schema == "retail-agentic-rollout-v2":
        return "rollout"
    if schema in {"goalbench-episode-v1", "goalbench-episode-v2"}:
        return "goalbench"
    if {"case", "trace", "merchant_operation", "delivered_text"} <= value.keys():
        return "case"
    if "simulations" in value:
        return "tau2"
    raise ValueError("Unsupported source schema; do not label arbitrary records as stateful")


class _Projection:
    """One local builder shares reference handling across the existing formats."""

    def __init__(self, source, ref, metadata, source_format, pointer="", line=None):
        self.source, self.ref, self.pointer, self.line = source, ref, pointer, line
        self.metadata, self.source_format = metadata, source_format
        self.sources, self.events, self.missing = [ref], [], []
        self.training_binding = {}
        self.namespace = canonical_json_sha256([
            metadata["run_id"], metadata["episode_id"], source_format, ref.sha256,
            pointer, line, "trace-projection-v1",
        ])[:24].lower()

    def reference(self, pointer="", *, file=None, line=None):
        if file is None:
            return TraceRef(file=self.ref, pointer=self.pointer + pointer, jsonl_line=self.line)
        return TraceRef(file=file, pointer=pointer, jsonl_line=line)

    def event(self, kind, origin, refs, *, visibility="RUNTIME_PRIVATE", payload=None, causes=None):
        event = TraceEvent(seq=len(self.events), event_id=f"{self.namespace}:{len(self.events)}",
                           kind=kind, origin=origin, visibility=visibility, source_refs=refs,
                           caused_by=causes or [], payload=payload or {})
        self.events.append(event)
        return event.event_id

    def recorded_model_calls(self, calls, pointer):
        for i, call in enumerate(_rows(calls, "model_calls")):
            path = f"{pointer}/{i}"
            if not isinstance(call.get("messages"), list):
                self.missing.append(f"{path}: MODEL_REQUEST_UNKNOWN")
                continue
            # References point at the recorded model view, not at the surrounding
            # trace row which can also contain snapshots or hidden goal patches.
            refs = [self.reference(path + "/messages")]
            if "tools" in call:
                refs.append(self.reference(path + "/tools"))
            request = self.event("model_request", "MODEL", refs, visibility="MODEL_PUBLIC",
                                 payload={"model": call.get("model", self.metadata["model"]),
                                          "view": "RECORDED_PROPOSER_INPUT", "model_call_index": i})
            if "output" in call:
                self.event("model_proposal", "MODEL", [self.reference(path + "/output")],
                           visibility="MODEL_PUBLIC", causes=[request])
            else:
                self.missing.append(f"{path}: MODEL_OUTPUT_UNKNOWN")
            if call.get("backend_receipt") is not None:
                self.event("provider_receipt", "MODEL", [self.reference(path + "/backend_receipt")], causes=[request])

    def observations(self, messages, pointer):
        pending, used = {}, set()
        for i, message in enumerate(_rows(messages, "messages")):
            path = f"{pointer}/{i}"
            role = message.get("role")
            origin = "USER" if role == "user" else "ENVIRONMENT" if role == "tool" else "UNKNOWN"
            causes, binding = [], "NOT_APPLICABLE"
            if role == "tool":
                call_id = message.get("id") or message.get("tool_call_id")
                if call_id in pending:
                    causes, binding = [pending.pop(call_id)], "RECORDED_CALL_ID"
                else:
                    binding = "UNKNOWN"
                    self.missing.append(f"{path}: TOOL_RESULT_BINDING_UNKNOWN")
            event = self.event("message_observation", origin, [self.reference(path)],
                               payload={"role": role, "binding": binding}, causes=causes)
            for call in message.get("tool_calls") or []:
                identifier = call.get("id") if isinstance(call, dict) else None
                if not isinstance(identifier, str) or not identifier or identifier in used:
                    if identifier in pending:
                        pending.pop(identifier)
                    self.missing.append(f"{path}: AMBIGUOUS_TOOL_CALL_ID")
                    continue
                used.add(identifier)
                pending[identifier] = event
        for identifier in pending:
            self.missing.append(f"TOOL_RESULT_MISSING:{identifier}")

    def execution(self, row, pointer):
        call = _object(row.get("call"), "execution.call")
        call_id = call.get("id")
        request = self.event("tool_call", "HARNESS", [self.reference(pointer + "/call")],
                             payload={"call_id": call_id, "name": call.get("name"), "view": "CONTROLLER_CALL"})
        backend = row.get("backend_execution") or {}
        state = backend.get("execution_state", "UNKNOWN")
        if state not in {"NOT_EXECUTED", "SUCCEEDED", "FAILED", "UNKNOWN"}:
            state = "UNKNOWN"
        result = row.get("result")
        invoked = backend.get("native_invoked", True if row.get("executed") is True else None)
        # executed=False alone cannot distinguish a preflight block from a tool
        # which mutated the world and then raised. Do not invent NOT_EXECUTED.
        if invoked is True:
            request = self.event("tool_dispatch", "HARNESS", [self.reference(pointer + "/call")], causes=[request],
                                 payload={"call_id": call_id, "observed_dispatch_time": None})
        if result is not None:
            identifiers = [result[k] for k in ("id", "tool_call_id") if isinstance(result, dict) and result.get(k) is not None]
            bound = all(identifier == call_id for identifier in identifiers)
            if not bound:
                self.missing.append(f"{pointer}: TOOL_RESULT_CALL_ID_MISMATCH")
            self.event("tool_result", "ENVIRONMENT", [self.reference(pointer + "/result")], causes=[request] if bound else [],
                       payload={"call_id": call_id if bound else identifiers[0], "expected_call_id": call_id,
                                "binding": "EXECUTION_RECORD" if bound else "MISMATCH",
                                "execution_state": state if bound else "UNKNOWN", "native_invoked": invoked,
                                "reported_error": result.get("error") if isinstance(result, dict) else None})
        else:
            self.missing.append(f"{pointer}: TOOL_RESULT_UNKNOWN")
        for key in ("underlying_result", "transport_result", "backend_execution", "recovery"):
            if key in row:
                self.event("execution_evidence", "HARNESS", [self.reference(pointer + "/" + key)], causes=[request], payload={"view": key})
        if "before" in row and "after" in row:
            self.event("state_delta", "ENVIRONMENT", [self.reference(pointer + "/before"), self.reference(pointer + "/after")],
                       payload={"representation": "BEFORE_AFTER_PAIR"}, causes=[request])
        for key in ("precheck", "readback"):
            if isinstance(row.get(key), dict):
                self.execution(row[key], pointer + "/" + key)
        for i, check in enumerate(row.get("financial_prechecks") or []):
            self.execution(check, f"{pointer}/financial_prechecks/{i}")

    def session(self, value, pointer=""):
        calls = value.get("model_calls") or []
        self.recorded_model_calls(calls, pointer + "/model_calls")
        if not calls:
            self.missing.append("MODEL_VIEW_UNKNOWN")
        self.observations(value.get("messages", []), pointer + "/messages")
        for i, event in enumerate(_rows(value.get("events", []), "controller events")):
            self.event("policy_decision", "HARNESS", [self.reference(f"{pointer}/events/{i}")],
                       payload={"decision": event.get("decision", "UNKNOWN"), "semantic_verdict": "NOT_EVALUATED"})
        for i, row in enumerate(_rows(value.get("executions", []), "executions")):
            self.execution(row, f"{pointer}/executions/{i}")
        for key in ("completion", "plans"):
            if key in value:
                self.event("terminal" if key == "completion" else "consent", "HARNESS", [self.reference(pointer + "/" + key)])
        self.snapshots(value, pointer)
        self.shadow_turns(value, pointer)

    def shadow_turns(self, value, pointer=""):
        """Project an explicit shadow record, never infer task success from a stop."""
        if "turn_decisions" not in value:
            return
        actions = {"STOP", "PAUSE", "RECONCILE", "CONTINUE_TOOLS", "HANDOFF", "WAIT_USER"}
        for i, row in enumerate(_rows(value["turn_decisions"], "turn_decisions")):
            if (row.get("schema_version") != "shadow-turn-v1" or row.get("mode") != "SHADOW"
                    or row.get("task_success") != "NOT_EVALUATED"
                    or row.get("case_complete") != "NOT_EVALUATED"
                    or not isinstance(row.get("action"), str)
                    or row.get("action") not in actions
                    or not isinstance(row.get("reason"), str) or not row["reason"].strip()
                    or not isinstance(row.get("facts"), dict)):
                raise ValueError("Unsupported or invalid shadow turn_decisions contract")
            self.event("turn_decision", "HARNESS", [self.reference(f"{pointer}/turn_decisions/{i}")],
                       visibility="RUNTIME_PRIVATE",
                       payload={"shadow": True, "mode": "SHADOW", "action": row["action"],
                                "reason": row["reason"], "task_success": "NOT_EVALUATED",
                                "case_complete": "NOT_EVALUATED"})

    def snapshots(self, value, pointer=""):
        if "initial_state" in value and "final_state" in value:
            self.event("state_delta", "ENVIRONMENT", [self.reference(pointer + "/initial_state"), self.reference(pointer + "/final_state")],
                       payload={"representation": "EPISODE_BEFORE_AFTER_PAIR"})


def _select(path, record_index):
    if type(record_index) is not int or record_index < 0:
        raise ValueError("record_index must be a nonnegative integer")
    text, ref = _read(path, "RAW", record_index)
    if Path(path).suffix.lower() == ".jsonl":
        rows = [(i + 1, json.loads(line)) for i, line in enumerate(text.split("\n")) if line.strip()]
        if record_index >= len(rows):
            raise ValueError("record_index out of range")
        line, record = rows[record_index]
        return _object(record, "record"), ref, "", line
    document = _object(json.loads(text), "source")
    _assert_working_pool_scope(document, "source")
    if "simulations" in document:
        simulations = _rows(document["simulations"], "simulations")
        if record_index >= len(simulations):
            raise ValueError("record_index out of range")
        return simulations[record_index], ref, f"/simulations/{record_index}", None
    if record_index:
        raise ValueError("A single JSON episode has only record_index=0")
    return document, ref, "", None


def _rollout(builder, record, evidence_path):
    builder.observations(record.get("messages", []), "/messages")
    builder.missing.extend(["MODEL_VIEW_UNKNOWN", "NATIVE_GROUP_SAMPLE_UPDATE_UNKNOWN"])
    for key in ("reward", "completion", "episode_protocol_violations"):
        if key in record:
            builder.event("reward_component" if key == "reward" else "terminal" if key == "completion" else "policy_decision",
                          "REWARD" if key == "reward" else "HARNESS", [builder.reference("/" + key)],
                          visibility="EVALUATION_PRIVATE" if key == "reward" else "RUNTIME_PRIVATE")
    if evidence_path is None:
        builder.missing.append("ENVIRONMENT_VIEW_UNKNOWN")
        return
    text, ref = _read(evidence_path, "ENVIRONMENT_EVIDENCE")
    builder.sources.append(ref)
    matches = []
    for line, value in enumerate(text.split("\n"), 1):
        if not value.strip():
            continue
        evidence = _object(json.loads(value), "rollout evidence")
        if evidence.get("evidence_sha256") == record.get("evidence_sha256"):
            matches.append((line, evidence))
    if not matches or not record.get("evidence_sha256"):
        raise ValueError("Rollout environment evidence binding missing")
    # Equal repeated sidecars bind equal content, not an extra sample occurrence.
    line, evidence = matches[0]
    if any(other != evidence for _, other in matches):
        raise ValueError("Conflicting environment evidence")
    _assert_working_pool_scope(evidence, "environment evidence")
    unsigned = {k: v for k, v in evidence.items() if k != "evidence_sha256"}
    if canonical_json_sha256(unsigned) != str(evidence["evidence_sha256"]).upper():
        raise ValueError("Environment evidence hash mismatch")
    if any(evidence.get(k) != record.get(k) for k in ("task_id", "user_seed", "rollout_stage")):
        raise ValueError("Rollout environment task/seed/stage binding mismatch")
    _check_tool_binding(record.get("messages", []), evidence)
    for key in ("initial_state", "final_state", "state_diff", "terminal_evaluator"):
        if key in evidence:
            builder.event("verifier_result" if key == "terminal_evaluator" else "state_delta",
                          "REWARD" if key == "terminal_evaluator" else "ENVIRONMENT",
                          [builder.reference("/" + key, file=ref, line=line)],
                          visibility="EVALUATION_PRIVATE", payload={"view": key, "independent_reevaluation": False})


def _goalbench(builder, record):
    runtime = _object(record.get("runtime", {}), "runtime")
    trace = _rows(record.get("trace", []), "goalbench trace")
    mirrored, has_mirror = [], False
    for row in trace:
        audit = (row.get("data") or {}).get("audit", {}) if isinstance(row.get("data"), dict) else {}
        if isinstance(audit, dict) and "model_calls" in audit:
            has_mirror = True
            mirrored.extend(_rows(audit["model_calls"], "decision model_calls"))
    if has_mirror and canonical_json_sha256(mirrored) != canonical_json_sha256(runtime.get("model_calls", [])):
        raise ValueError("GoalBench mirrored model call evidence mismatch")
    if runtime.get("schema_version") == "aftersales-episode-v1" or "executions" in runtime:
        builder.session(runtime, "/runtime")
    else:
        builder.recorded_model_calls(runtime.get("model_calls", []), "/runtime/model_calls")
        if not runtime.get("model_calls"):
            builder.missing.append("MODEL_VIEW_UNKNOWN")
        builder.shadow_turns(runtime, "/runtime")
    # audit.model_calls in decision rows is a copy of runtime.model_calls in the
    # native producer, not another inference. Keep the row privately as evidence.
    for i, row in enumerate(trace):
        path = f"/trace/{i}"
        if row.get("kind") == "execution":
            if "executions" not in runtime:
                builder.execution(row.get("data", row), path + ("/data" if "data" in row else ""))
        else:
            builder.event("scenario_observation", "USER" if row.get("kind") == "user" else "HARNESS", [builder.reference(path)])
    builder.snapshots(record)
    for key in ("stop_reason", "user_events"):
        if key in record:
            builder.event("terminal" if key == "stop_reason" else "scenario_private", "HARNESS", [builder.reference("/" + key)],
                          visibility="EVALUATION_PRIVATE")


def _case(builder, record):
    for i, row in enumerate(_rows(record.get("trace"), "case trace")):
        path = f"/trace/{i}"
        data = row.get("data") or {}
        role = data.get("role") if isinstance(data, dict) else None
        if row.get("kind") == "CONVERSATION" and role == "model_request":
            detail = data.get("detail") or {}
            if isinstance(detail.get("messages"), list):
                refs = [builder.reference(path + "/data/detail/messages")]
                if "tools" in detail:
                    refs.append(builder.reference(path + "/data/detail/tools"))
                builder.event("model_request", "MODEL", refs, visibility="MODEL_PUBLIC",
                              payload={"view": "RECORDED_PROPOSER_INPUT"})
                continue
        if row.get("kind") == "CONVERSATION" and role == "tool_result":
            builder.event("tool_result", "ENVIRONMENT", [builder.reference(path)],
                          payload={"call_id": None, "binding": "UNKNOWN", "execution_state": "UNKNOWN"})
            builder.missing.append(f"{path}: CALL_ID_UNKNOWN")
        else:
            builder.event("case_event", "UNKNOWN", [builder.reference(path)], payload={"kind": row.get("kind")})
    for key in ("case", "merchant_operation", "delivered_text"):
        builder.event("terminal" if key == "case" else "business_evidence", "HARNESS", [builder.reference("/" + key)])
    if not any(e.kind == "model_request" for e in builder.events):
        builder.missing.append("MODEL_VIEW_UNKNOWN")


def _metadata_record(record, source_format):
    if source_format == "goalbench":
        result = dict(_object(record.get("runtime", {}), "runtime"))
        # Runtime task_id='external' is a host placeholder, not the benchmark task.
        result["task_id"] = record.get("task_id", "UNKNOWN")
        for key in ("run_id", "episode_id", "model", "guard_mode", "variant"):
            top, nested = record.get(key), result.get(key)
            if top is None or top == "UNKNOWN":
                continue
            if nested is not None and nested != "UNKNOWN" and top != nested:
                raise ValueError(f"GoalBench {key} metadata conflict")
            result[key] = top
        return result
    if source_format == "case":
        case = _object(record["case"], "case")
        return {"task_id": record.get("task_id", "UNKNOWN"), "episode_id": case.get("case_id")}
    return record


def _training_trace(builder, record, path):
    """Bind one native occurrence after logs are frozen; never guess its group."""
    text, ref = _read(path, "TRAINER_EVIDENCE")
    if builder.line is None:
        raise ValueError("Training trace requires an actual JSONL rollout occurrence")
    raw = Path(builder.ref.path).read_bytes()
    offset = sum(len(value) + 1 for value in raw.split(b"\n")[:builder.line - 1])
    candidates = []
    for line, value in enumerate(text.split("\n"), 1):
        if not value.strip():
            continue
        row = _object(json.loads(value), "training trace row")
        bound = row.get("legacy_refs", {}).get("raw", {})
        if Path(bound.get("path", "")).resolve() == Path(builder.ref.path) and bound.get("byte_offset") == offset:
            candidates.append((line, row))
    if len(candidates) != 1:
        raise ValueError("Training trace occurrence missing or ambiguous")
    line, row = candidates[0]
    unsigned = {key: value for key, value in row.items() if key != "trace_sha256"}
    if (row.get("schema_version") != "retail-training-harness-trace-v1" or row.get("guard_mode") != "AUDIT"
            or row.get("outcome") != "REWARD_RECORDED" or row.get("trace_is_training_authority") is not False
            or row.get("trace_sha256") != canonical_json_sha256(unsigned)
            or str(row.get("task_id")) != str(record.get("task_id")) or row.get("user_seed") != record.get("user_seed")
            or row.get("reward") != (record.get("reward") or {}).get("reward")):
        raise ValueError("Training trace content/rollout binding differs")
    for key in ("run_id", "episode_id"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError("Training trace lacks native occurrence identity")
    bound = row["legacy_refs"]["raw"]
    length = bound.get("byte_length")
    if type(length) is not int or length <= 0:
        raise ValueError("Invalid native row byte length")
    content = raw[offset:offset + length]
    # Canonical equality alone could accidentally accept the same repeated row
    # from another occurrence. The byte offset, line size and raw hash bind all.
    physical = raw.split(b"\n")[builder.line - 1]
    expected_length = len(physical) + (1 if offset + len(physical) < len(raw) else 0)
    if (length != expected_length or hashlib.sha256(content).hexdigest().upper() != bound.get("sha256")
            or canonical_json_sha256(record) != bound.get("record_sha256")
            or json.loads(content) != record):
        raise ValueError("Training trace references another raw occurrence")
    environment = _object(row.get("legacy_refs", {}).get("evidence"), "training environment reference")
    if not isinstance(environment.get("path"), str) or not environment["path"]:
        raise ValueError("Training environment path is missing")
    environment_path = Path(environment["path"]).resolve()
    try:
        _, environment_ref = _read(environment_path, "ENVIRONMENT_EVIDENCE")
        environment_bytes = environment_path.read_bytes()
    except OSError as exc:
        raise ValueError("Training environment evidence is unavailable") from exc
    start, size = environment.get("byte_offset"), environment.get("byte_length")
    if (type(start) is not int or type(size) is not int or start < 0 or size <= 0
            or start + size > len(environment_bytes)
            or (start and environment_bytes[start - 1:start] != b"\n")):
        raise ValueError("Training environment byte range is invalid")
    evidence_content = environment_bytes[start:start + size]
    if (start + size != len(environment_bytes) and not evidence_content.endswith(b"\n")):
        raise ValueError("Training environment byte range is not a complete JSONL row")
    evidence = _object(json.loads(evidence_content), "training environment evidence")
    if (hashlib.sha256(evidence_content).hexdigest().upper() != environment.get("sha256")
            or canonical_json_sha256(evidence) != environment.get("record_sha256")
            or evidence.get("evidence_sha256") != record.get("evidence_sha256")
            or evidence.get("evidence_sha256") != canonical_json_sha256({k: v for k, v in evidence.items() if k != "evidence_sha256"})
            or str(evidence.get("task_id")) != str(record.get("task_id")) or evidence.get("user_seed") != record.get("user_seed")):
        raise ValueError("Training environment evidence binding differs")
    if environment_ref not in builder.sources:
        builder.sources.append(environment_ref)
    binding = _object(row.get("training_binding"), "training_binding")
    if binding.get("group_id") is not None or binding.get("update_id") is not None:
        raise ValueError("This trace version cannot attest exact GRPO groups or completed updates")
    generation = _object(row.get("generation"), "generation")
    from src.training.harness_trace import capture_generation, unknown_generation
    if generation.get("status") == "CAPTURED":
        if generation.get("content_sha256") != canonical_json_sha256({k: v for k, v in generation.items() if k != "content_sha256"}):
            raise ValueError("Training generation content hash mismatch")
        if generation.get("final_loss_mask") is not None:
            raise ValueError("Generation source mask is not the final loss mask")
        expected = capture_generation(
            generation_batch_index=binding.get("generation_batch_index"), batch_row_index=binding.get("batch_row_index"),
            observed_optimizer_step=binding.get("observed_optimizer_step"),
            prompt_token_ids=generation.get("prompt_token_ids"), completion_token_ids=generation.get("completion_token_ids"),
            model_observation_mask=generation.get("model_observation_mask"), trainer_messages=generation.get("trainer_messages"),
        )
    elif generation.get("status") != "UNKNOWN":
        raise ValueError("Unsupported training generation status")
    else:
        expected = unknown_generation()
    if expected != {"generation": generation, "training_binding": binding}:
        raise ValueError("Training generation schema or binding semantics differ")
    builder.sources.append(ref)
    builder.training_binding = {**binding, "native_run_id": row["run_id"], "native_episode_id": row["episode_id"],
                                "guard_mode": "AUDIT", "source": "NATIVE_TRAINER_SIDECAR"}
    builder.event("training_generation", "MODEL", [builder.reference("/generation", file=ref, line=line)],
                  visibility="RUNTIME_PRIVATE", payload={"status": generation["status"], "view": "GENERATION_OUTPUT_NOT_PER_TURN_REQUEST",
                                                         "final_loss_mask_status": "UNKNOWN"})
    builder.event("training_binding", "HARNESS", [builder.reference("/training_binding", file=ref, line=line)],
                  payload={"guard_mode": "AUDIT", "native_run_id": row["run_id"], "native_episode_id": row["episode_id"],
                           "group_and_completed_update": "UNKNOWN", "independent_reevaluation": False})


def project_source(source_path: Path, *, format_name="auto", record_index=0,
                   manifest_path: Path | None = None, evidence_path: Path | None = None,
                   training_trace_path: Path | None = None) -> TraceBundle:
    record, ref, pointer, line = _select(source_path, record_index)
    _assert_working_pool_scope(record, "record")
    detected = "tau2" if pointer.startswith("/simulations/") else _format(record)
    requested = {"stateful": "session", "goalbench-v1": "goalbench", "goalbench-v2": "goalbench"}.get(format_name, format_name)
    if requested != "auto" and requested != detected:
        raise ValueError("Explicit format conflicts with source schema")
    manifest, manifest_ref = {}, None
    if manifest_path is not None:
        text, manifest_ref = _read(manifest_path, "MANIFEST")
        manifest = _object(json.loads(text), "manifest")
        _assert_working_pool_scope(manifest, "manifest")
    metadata_record = _metadata_record(record, detected)
    _assert_working_pool_scope(metadata_record, "source runtime metadata")
    metadata = resolve_episode_metadata(metadata_record, manifest, source_sha256=ref.sha256, record_index=record_index)
    builder = _Projection(record, ref, metadata, detected, pointer, line)
    if manifest_ref:
        builder.sources.append(manifest_ref)
    builder.event("source_record", "UNKNOWN", [builder.reference()], visibility="EVALUATION_PRIVATE",
                  payload={"source_format": detected, "legacy_case_ids_migrated": False})
    if detected == "session":
        builder.session(record)
    elif detected == "rollout":
        _rollout(builder, record, evidence_path)
    elif detected == "goalbench":
        _goalbench(builder, record)
    elif detected == "case":
        _case(builder, record)
    else:
        builder.observations(record.get("messages", []), "/messages")
        builder.missing.append("MODEL_VIEW_UNKNOWN")
        for key in ("reward_info", "termination_reason"):
            if key in record:
                builder.event("verifier_result" if key == "reward_info" else "terminal", "VERIFIER" if key == "reward_info" else "HARNESS",
                              [builder.reference("/" + key)], visibility="EVALUATION_PRIVATE")
    if evidence_path is not None and detected != "rollout":
        raise ValueError("Environment evidence sidecar is only supported for rollout sources")
    if training_trace_path is not None:
        if detected != "rollout":
            raise ValueError("Training trace sidecar is only supported for rollout sources")
        _training_trace(builder, record, training_trace_path)
    bundle = TraceBundle(manifest=TraceManifest(
        **metadata, source_format=detected, sources=builder.sources, source_record_sha256=canonical_json_sha256(record),
        missing=sorted(set(builder.missing)), training_binding={**{k: record.get(k) for k in ("group_id", "sample_id", "update_id")},
                                                             **builder.training_binding},
    ), events=builder.events)
    verify_sources(bundle)
    return bundle


def _verified_record(bundle):
    verify_sources(bundle)
    roots = [e for e in bundle.events if e.kind == "source_record"]
    if len(roots) != 1 or len(roots[0].source_refs) != 1:
        raise ValueError("Projection requires exactly one source record reference")
    ref = roots[0].source_refs[0]
    if ref.file.role != "RAW":
        raise ValueError("Selected source record must be a RAW reference")
    record = _object(resolve_ref(ref), "selected record")
    if canonical_json_sha256(record) != bundle.manifest.source_record_sha256:
        raise ValueError("Selected source record hash mismatch")
    if bundle.manifest.source_format == "tau2":
        if not re.fullmatch(r"/simulations/(0|[1-9][0-9]*)", ref.pointer) or ref.jsonl_line is not None:
            raise ValueError("Invalid tau2 selected record reference")
        document = _object(resolve_ref(TraceRef(file=ref.file)), "tau2 source envelope")
        _assert_working_pool_scope(document, "tau2 source envelope")
        _rows(document.get("simulations"), "simulations")
        if int(ref.pointer.rsplit("/", 1)[-1]) != ref.file.record_index:
            raise ValueError("Tau2 record_index and selected pointer disagree")
    elif ref.pointer or _format(record) != bundle.manifest.source_format:
        raise ValueError("Selected record schema/location mismatch")
    if ref.jsonl_line is not None:
        text, _ = _read(Path(ref.file.path), "RAW", ref.file.record_index)
        logical_index = sum(bool(line.strip()) for line in text.split("\n")[:ref.jsonl_line - 1])
        if logical_index != ref.file.record_index:
            raise ValueError("JSONL record_index and physical source line disagree")
    manifests = [source for source in bundle.manifest.sources if source.role == "MANIFEST"]
    if len(manifests) > 1:
        raise ValueError("Projection has conflicting manifest sources")
    native_manifest = resolve_ref(TraceRef(file=manifests[0])) if manifests else {}
    _assert_working_pool_scope(record, "selected record")
    _assert_working_pool_scope(native_manifest, "source manifest")
    metadata_record = _metadata_record(record, bundle.manifest.source_format)
    _assert_working_pool_scope(metadata_record, "source runtime metadata")
    expected = resolve_episode_metadata(metadata_record, native_manifest,
                                        source_sha256=ref.file.sha256, record_index=ref.file.record_index or 0)
    for key, value in expected.items():
        if getattr(bundle.manifest, key) != value:
            raise ValueError(f"Projection {key} differs from its source identity")
    training_sources = [source for source in bundle.manifest.sources if source.role == "TRAINER_EVIDENCE"]
    if training_sources:
        if len(training_sources) != 1 or bundle.manifest.source_format != "rollout":
            raise ValueError("Training evidence requires one bound rollout sidecar")
        checked = _Projection(record, ref.file, expected, "rollout", ref.pointer, ref.jsonl_line)
        _training_trace(checked, record, Path(training_sources[0].path))
        bindings = {**{k: record.get(k) for k in ("group_id", "sample_id", "update_id")}, **checked.training_binding}
        if bundle.manifest.training_binding != bindings:
            raise ValueError("Projection training binding differs from native evidence")
        observed_events = [e for e in bundle.events if e.kind in {"training_generation", "training_binding"}]
        def semantic(event):
            return event.kind, event.origin, event.visibility, event.source_refs, event.payload
        if [semantic(e) for e in observed_events] != [semantic(e) for e in checked.events]:
            raise ValueError("Projection training events differ from native evidence")
    else:
        legacy_binding = {k: record.get(k) for k in ("group_id", "sample_id", "update_id")}
        if (bundle.manifest.training_binding != legacy_binding
                or any(e.kind in {"training_generation", "training_binding"} for e in bundle.events)):
            raise ValueError("Projection training binding has no source evidence")
    return ref, record


def _request_location(bundle, ref, root, record):
    if ref.file != root.file or ref.jsonl_line != root.jsonl_line:
        raise ValueError("Model request must belong to the selected raw episode")
    prefix = {"session": "/model_calls", "goalbench": "/runtime/model_calls"}.get(bundle.manifest.source_format)
    if prefix:
        match = re.fullmatch(re.escape(root.pointer + prefix) + r"/(0|[1-9][0-9]*)/(messages|tools)", ref.pointer)
        if match:
            return ref.pointer.rsplit("/", 1)
    elif bundle.manifest.source_format == "case":
        match = re.fullmatch(r"/trace/(0|[1-9][0-9]*)/data/detail/(messages|tools)", ref.pointer)
        if match:
            row = record["trace"][int(match[1])]
            if row.get("kind") == "CONVERSATION" and row.get("data", {}).get("role") == "model_request":
                return ref.pointer.rsplit("/", 1)
    raise ValueError("Reference is not a captured model request for this schema")


def public_model_views(bundle: TraceBundle) -> list[dict[str, Any]]:
    """Read only captured model request views, not the full private audit trace.

    This is an offline inspection API, not a replacement Agent context builder.
    It does not redact leaks that already occurred inside an actual request.
    """
    root, record = _verified_record(bundle)
    views = []
    for event in bundle.events:
        if event.kind != "model_request" or event.visibility != "MODEL_PUBLIC" or event.origin != "MODEL":
            continue
        value = {"event_id": event.event_id}
        request_path = None
        for ref in event.source_refs:
            parent, field = _request_location(bundle, ref, root, record)
            if (request_path is not None and parent != request_path) or field in value:
                raise ValueError("Model request mixes captured calls or repeats a field")
            request_path = parent
            value[field] = resolve_ref(ref)
        if "messages" not in value:
            raise ValueError("Model request messages are missing")
        views.append(value)
    return views


def write_projection(bundle: TraceBundle, output_dir: Path) -> dict[str, str]:
    # Revalidate record identity and request semantics, not just well-formed refs.
    public_model_views(bundle)
    output = Path(output_dir).resolve()
    # Never merge into a prior output or source directory, even when empty.
    output.mkdir(parents=True, exist_ok=False)
    events_path = output / "harness.trace.v1.jsonl"
    events_text = "".join(json.dumps(event.model_dump(mode="json"), ensure_ascii=False) + "\n" for event in bundle.events)
    with events_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(events_text)
    artifact = {"schema_version": "policy-harness-projection-artifact-v1", "manifest": bundle.manifest.model_dump(mode="json"),
                "event_count": len(bundle.events), "trace_file": events_path.name,
                "trace_sha256": hashlib.sha256(events_path.read_bytes()).hexdigest().upper(),
                "projector_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper()}
    root = Path(__file__).resolve().parents[1]
    artifact["projector_dependencies_sha256"] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest().upper()
        for name in ("evaluation/trace_projection.py", "evaluation/evidence_adapter.py", "evaluation/lineage.py",
                     "contracts/trace.py", "contracts/episode.py", "contracts/json_io.py")
    }
    if any(source.role == "TRAINER_EVIDENCE" for source in bundle.manifest.sources):
        name = "src/training/harness_trace.py"
        artifact["projector_dependencies_sha256"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest().upper()
    # A failed final check leaves only an incomplete trace, never a completion
    # manifest that downstream consumers could mistake for a successful export.
    _verified_record(bundle)
    path = output / "manifest.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(artifact, stream, ensure_ascii=False, indent=2)
    return {"manifest": str(path), "events": str(events_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--format", default="auto", choices=["auto", "session", "rollout", "goalbench", "case", "tau2"])
    parser.add_argument("--record-index", type=int, default=0)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--training-trace", type=Path, help="Frozen opt-in guarded-training sidecar; no group/update inference")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    bundle = project_source(args.source, format_name=args.format, record_index=args.record_index,
                            manifest_path=args.manifest, evidence_path=args.evidence, training_trace_path=args.training_trace)
    print(json.dumps(write_projection(bundle, args.output_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
