"""Read frozen legacy artifacts into a common evidence view without rewriting them."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from contracts.episode import CandidateFinding, EpisodeEvidence, EvidenceRef
from evaluation.lineage import baseline_config_digest
from contracts.json_io import canonical_json_sha256


def _read(path: Path, role: str):
    path = path.resolve()
    data = path.read_bytes()
    reference = EvidenceRef(path=str(path), sha256=hashlib.sha256(data).hexdigest().upper(), role=role)
    return data.decode("utf-8-sig"), reference


def _json(path: Path | None, role: str):
    if path is None:
        return {}, []
    text, reference = _read(path, role)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError(f"{role} must be a JSON object")
    return value, [reference]


def _assert_working_pool_scope(value, location):
    """A final-holdout declaration at any supported metadata layer is binding.

    Inspect only metadata containers, never message text, tool arguments or task
    descriptions. In particular, an ordinary source_split=TEST is not itself a
    final-holdout declaration. Missing legacy markers retain their prior meaning.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a JSON object")
    role = str(value.get("usage_role", "")).strip().upper()
    marker = value.get("final_holdout")
    if role in {"FINAL_HOLDOUT", "HOLDOUT"} or marker is True:
        raise ValueError(f"Final holdout at {location} cannot enter the working review pool")
    if marker is not None and type(marker) is not bool:
        raise ValueError(f"Invalid final_holdout marker at {location}: expected a boolean")
    for key in ("info", "source_data"):
        nested = value.get(key)
        if nested is not None:
            _assert_working_pool_scope(nested, f"{location}.{key}")


def _lineage(path):
    value, refs = _json(path, "LINEAGE")
    _assert_working_pool_scope(value, "lineage")
    declared = str(value.get("usage_role", "UNKNOWN")).upper()
    # Compatibility with the existing frozen development-baseline configuration.
    if value.get("name") == "retail_baseline_20_v1" and value.get("status") == "FROZEN":
        declared = "DEVELOPMENT"
    if declared not in {"TRAIN", "DEVELOPMENT", "UNKNOWN"}:
        raise ValueError("Unsupported usage_role in lineage receipt")
    source_split = str(value.get("source_split", value.get("source_data", {}).get("source_split", "UNKNOWN"))).upper()
    if source_split not in {"TRAIN", "TEST", "UNKNOWN"}:
        raise ValueError("Unsupported source split")
    if source_split == "TEST" and declared == "TRAIN":
        raise ValueError("Official TEST cannot be relabeled TRAIN")
    return value, refs, declared, source_split


def _reward(value):
    if isinstance(value, dict):
        # Staged reward is not terminal task success.
        if "terminal_environment_reward" in value:
            value = value["terminal_environment_reward"]
        elif "terminal_success" in value and type(value["terminal_success"]) is bool:
            value = float(value["terminal_success"])
        elif value.get("reward_mode"):
            value = None  # Unknown scalar reward semantics do not establish terminal success.
        else:
            value = value.get("reward")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _findings(messages, reward, completion, controller, include_controls):
    result = []

    def add(code, detail, indices=None, event=None):
        result.append(CandidateFinding(code=code, detail=detail, step_indices=indices or [],
                                       controller_event_index=event))

    pending, used = {}, set()
    for index, message in enumerate(messages):
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            add("MALFORMED_TOOL_CALL", "Tool calls are not a list", [index])
            calls = []
        if message.get("role") == "assistant" and calls:
            if str(message.get("content") or "").strip():
                add("TEXT_TOOL_MIX", "Assistant text accompanies tool calls", [index])
            if len(calls) > 1:
                add("MULTIPLE_TOOL_CALLS", "Multiple calls in one assistant turn", [index])
            for call in calls:
                if not isinstance(call, dict):
                    add("MALFORMED_TOOL_CALL", "Tool call is not an object", [index])
                    continue
                identifier = call.get("id")
                if not isinstance(identifier, str) or not identifier or identifier in used:
                    add("TOOL_CALL_ID_INVALID", "Missing or repeated call identity", [index])
                else:
                    pending[identifier] = index
                    used.add(identifier)
        if message.get("role") == "tool":
            identifier = message.get("tool_call_id") or message.get("id")
            if not isinstance(identifier, str) or identifier not in pending:
                add("TOOL_RESULT_UNBOUND", "Unbound, duplicate or wrong tool result", [index])
            else:
                pending.pop(identifier)
            if message.get("error") is True:
                add("TOOL_ERROR", "Tool error: attribution requires review", [index])
    for index in pending.values():
        add("TOOL_RESULT_MISSING", "Call has no corresponding result", [index])
    if reward == 0:
        add("TASK_FAILURE_CANDIDATE", "Recorded task outcome is zero; cause not established")
    reason = completion.get("stop_reason") or completion.get("termination_reason")
    if reason == "MODEL_EOS_BEFORE_USER_STOP":
        add("EARLY_MODEL_STOP", "Model ended before recorded user stop")
    if reason in {"CONTEXT_LIMIT", "COMPLETION_BUDGET_EXHAUSTED", "TOOL_ITERATION_LIMIT", "max_steps", "max_errors"}:
        add("BUDGET_OR_RUNTIME_STOP", f"Recorded stop: {reason}")
    if completion.get("reasons") or completion.get("error_message"):
        add("RUNTIME_EXCEPTION", "Recorded runtime rejection/error; not automatically model failure")
    for index, event in enumerate(controller):
        if event.get("decision") == "RESULT_UNKNOWN":
            add("WRITE_RESULT_UNKNOWN", "Controller cannot establish the write result", event=index)
    if reward == 1 and result:
        add("SUCCESS_WITH_FINDINGS", "Task outcome is successful but review triggers remain")
    if not result and include_controls:
        add("SUCCESS_CONTROL" if reward == 1 else "CONTROL_UNSCORED",
            "Comparison control, not human-reviewed gold")
    return result


def _check_tool_binding(messages, evidence):
    """Check the native sidecar's call/result projection against the raw record."""
    results = {str(m.get("id")): m for m in messages if m.get("role") == "tool" and m.get("id")}
    trace = []
    for index, message in enumerate(messages):
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                raise ValueError("Cannot bind environment evidence to malformed tool calls")
            result = results.get(str(call.get("id")))
            trace.append({"message_index": index, "call_id": str(call.get("id")),
                          "name": str(call.get("name")), "arguments": call.get("arguments"),
                          "result": {"content": result.get("content"), "error": bool(result.get("error"))}
                          if result else None})
    if canonical_json_sha256(trace) != canonical_json_sha256(evidence.get("tool_trace", [])):
        raise ValueError("Rollout/environment tool evidence mismatch")


def resolve_episode_metadata(record, manifest, *, source_sha256, record_index=0):
    """Resolve explicit episode identity for new projections without changing legacy cases.

    Known metadata must agree across the raw record and manifest. Missing fields
    stay UNKNOWN; a format name or controller variant cannot invent model/guard
    facts. Derived occurrence IDs bind both the original file and record index.
    The function is pure: it neither reads files nor mutates either input.
    """
    if not isinstance(record, dict) or not isinstance(manifest, dict):
        raise ValueError("Episode metadata requires record and manifest objects")
    if (not isinstance(source_sha256, str) or len(source_sha256) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in source_sha256)):
        raise ValueError("source_sha256 must be a SHA-256 file identity")
    if type(record_index) is not int or record_index < 0:
        raise ValueError("record_index must be a non-negative integer")

    def known(value, field):
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError(f"Invalid {field} metadata value")
        value = str(value).strip()
        return None if not value or value == "UNKNOWN" else value

    def agree(field, *values):
        declared = [v for value in values if (v := known(value, field)) is not None]
        if len(set(declared)) > 1:
            raise ValueError(f"Episode metadata {field} conflict")
        return declared[0] if declared else None

    agent = manifest.get("agent") or {}
    if not isinstance(agent, dict):
        raise ValueError("Manifest agent metadata must be an object")
    run = agree("run_id", record.get("run_id"), manifest.get("run_id"))
    # Session.record retains a controller session_id as well as its outer
    # episode_id. They are different namespaces, not conflicting aliases.
    native_episode = known(record.get("episode_id"), "episode_id") or known(record.get("id"), "id")
    episode = agree("episode_id", native_episode, manifest.get("episode_id"))
    task = agree("task_id", record.get("task_id"), manifest.get("task_id"))
    if "task_ids" in manifest:
        ids = manifest["task_ids"]
        if not isinstance(ids, list) or any(known(i, "task_ids") is None for i in ids):
            raise ValueError("Invalid manifest task scope")
        if task is not None and task not in {known(i, "task_ids") for i in ids}:
            raise ValueError("Episode task is outside the manifest task scope")
    model = agree("model", record.get("model"), agent.get("model"), manifest.get("model"))
    guard = agree("guard_mode", record.get("guard_mode"), manifest.get("guard_mode"))
    if guard is not None and guard not in {"OFF", "AUDIT", "ENFORCE"}:
        raise ValueError("Invalid guard_mode metadata value")
    variant = agree("variant", record.get("variant"), manifest.get("variant"))
    if record.get("schema_version") == "aftersales-episode-v1":
        expected = {"baseline": "OFF", "controlled": "ENFORCE"}.get(variant)
        if expected is not None and guard is not None and guard != expected:
            raise ValueError("Episode guard_mode conflicts with its aftersales variant")
    digest = source_sha256.lower()
    session = known(record.get("session_id"), "session_id")
    derived_episode = ("derived-session-" + canonical_json_sha256([session, digest, record_index]).lower()
                       if session else f"derived-{digest}-{record_index}")
    return {"run_id": run or f"source-{digest}",
            "episode_id": episode or derived_episode,
            "task_id": task or "UNKNOWN", "model": model or "UNKNOWN", "guard_mode": guard or "UNKNOWN",
            "identity_origin": "NATIVE" if run and episode else "DERIVED", "metadata_version": "native-v2"}


def adapt_source(source_path: Path, *, format_name: str, manifest_path: Path | None = None,
                 lineage_path: Path | None = None, evidence_path: Path | None = None,
                 task_id: str | None = None, include_controls: bool = False,
                 metadata_version: str = "legacy-v1") -> list[EpisodeEvidence]:
    if metadata_version not in {"legacy-v1", "native-v2"}:
        raise ValueError("Unsupported metadata_version")
    lineage, lineage_refs, usage, source_split = _lineage(lineage_path)
    manifest, manifest_refs = _json(manifest_path, "MANIFEST")
    _assert_working_pool_scope(manifest, "manifest")
    expected_lineage = str(manifest.get("baseline_config_sha256") or "").upper()
    observed_lineage = (baseline_config_digest(lineage)
                        if lineage.get("name") == "retail_baseline_20_v1" and "baseline_config_sha256" in lineage
                        else lineage_refs[0].sha256 if lineage_refs else None)
    lineage_mismatch = bool(expected_lineage and observed_lineage and observed_lineage != expected_lineage)
    if expected_lineage and lineage.get("name") == "retail_baseline_20_v1":
        lineage_mismatch = lineage_mismatch or str(lineage.get("baseline_config_sha256", "")).upper() != observed_lineage
    text, raw_ref = _read(source_path, "RAW")
    sidecars, sidecar_refs = {}, []
    if evidence_path:
        sidecar_text, ref = _read(evidence_path, "ENVIRONMENT_EVIDENCE")
        sidecar_refs = [ref]
        for line in sidecar_text.splitlines():
            if not line.strip():
                continue
            sidecar = json.loads(line)
            _assert_working_pool_scope(sidecar, "environment_evidence")
            identity = str(sidecar.get("evidence_sha256", "")).upper()
            unsigned = {k: v for k, v in sidecar.items() if k != "evidence_sha256"}
            if canonical_json_sha256(unsigned) != identity:
                raise ValueError("Environment evidence hash mismatch")
            if identity in sidecars and sidecars[identity] != sidecar:
                raise ValueError("Duplicate conflicting environment evidence")
            sidecars[identity] = sidecar
    payload = None
    if format_name == "rollout":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        _assert_working_pool_scope(payload, "source")
        if format_name == "tau2":
            records = payload.get("simulations")
            if not isinstance(records, list):
                raise ValueError("Tau2 source requires simulations")
        elif format_name == "stateful":
            records = [payload]
            if not task_id:
                raise ValueError("Stateful logs without task metadata require an explicit task_id")
        else:
            raise ValueError("Unsupported source format")
    info = payload.get("info", {}) if isinstance(payload, dict) else {}
    output, seen = [], set()
    for index, record in enumerate(records):
        _assert_working_pool_scope(record, f"trajectory[{index}]")
        task = str(record.get("task_id") or task_id or "")
        if not task or task == "UNKNOWN":
            raise ValueError("Task identity is required")
        if task_id and task != task_id:
            continue
        if lineage.get("task_ids") and task not in set(map(str, lineage["task_ids"])):
            raise ValueError("Task is outside the supplied lineage task scope")
        if manifest.get("task_ids") and task not in set(map(str, manifest["task_ids"])):
            raise ValueError("Task is outside the supplied run manifest scope")
        metadata = (resolve_episode_metadata(record, manifest, source_sha256=raw_ref.sha256, record_index=index)
                    if metadata_version == "native-v2" else None)
        record_hash = canonical_json_sha256(record)
        native_id = record.get("id") or record.get("episode_id") or record.get("session_id")
        episode = metadata["episode_id"] if metadata else str(native_id or f"legacy-{raw_ref.sha256.lower()}-{index}")
        if episode in seen:
            raise ValueError("Duplicate episode identity in source")
        seen.add(episode)
        messages = record.get("messages")
        if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
            raise ValueError("Complete messages must be a list of objects")
        environment = None
        requested = record.get("evidence_sha256")
        if requested and evidence_path:
            environment = sidecars.get(str(requested).upper())
            if environment is None or str(environment.get("task_id")) != task:
                raise ValueError("Rollout/environment binding mismatch")
            if (environment.get("user_seed") != record.get("user_seed")
                    or environment.get("rollout_stage") != record.get("rollout_stage")):
                raise ValueError("Rollout/environment seed or stage mismatch")
            _check_tool_binding(messages, environment)
        elif format_name == "rollout" and evidence_path:
            raise ValueError("Rollout has no environment evidence binding")
        reward = _reward(record.get("reward_info", record.get("reward")))
        if record.get("reward_eligible") is False:
            reward = None
        completion = dict(record.get("completion") or {})
        if "termination_reason" in record:
            completion["termination_reason"] = record["termination_reason"]
        if record.get("reasons"):
            completion["reasons"] = record["reasons"]
        events = record.get("events", []) if format_name == "stateful" else []
        if not isinstance(events, list) or any(not isinstance(e, dict) for e in events):
            raise ValueError("Controller events must be a list of objects")
        findings = _findings(messages, reward, completion, events, include_controls)
        if lineage_mismatch:
            findings.append(CandidateFinding(
                code="LINEAGE_CONFIG_HASH_MISMATCH", detail=(
                    "Current split configuration does not match the historical run's bound configuration; "
                    "partition values are declarations requiring review. Expected=" + expected_lineage
                    + "; observed=" + observed_lineage
                )))
        if not findings:
            continue
        agent_info = info.get("agent_info", {})
        manifest_model = manifest.get("agent", {}).get("model")
        if manifest_model and agent_info.get("llm") and manifest_model != agent_info["llm"]:
            raise ValueError("Run manifest model conflicts with raw source model")
        versions = {
            "model": manifest.get("agent", {}).get("model") or agent_info.get("llm") or "UNKNOWN",
            "harness": manifest.get("agent", {}).get("implementation") or "UNKNOWN",
            "environment": manifest.get("upstream_commit") or "UNKNOWN",
            "reward": record.get("reward", {}).get("reward_mode", "UNKNOWN") if isinstance(record.get("reward"), dict) else "UNKNOWN",
            "evaluator": manifest.get("evaluation", {}),
        }
        if format_name == "stateful":
            versions.update(model="OFFLINE_SCRIPT" if manifest.get("scope", "").startswith("offline_scripted") else "UNKNOWN",
                            harness=manifest.get("sources_sha256", {}).get("stateful_retail_agent.py", "UNKNOWN"),
                            environment=manifest.get("upstream_commit", "UNKNOWN"))
        if metadata:
            if metadata["model"] != "UNKNOWN" and agent_info.get("llm") and metadata["model"] != agent_info["llm"]:
                raise ValueError("Episode metadata model conflicts with raw source model")
            versions.update(model=metadata["model"] if metadata["model"] != "UNKNOWN" else agent_info.get("llm") or "UNKNOWN",
                            metadata_version=metadata_version)
        output.append(EpisodeEvidence(
            source_format=format_name, run_id=metadata["run_id"] if metadata else str(manifest.get("run_id") or f"source-{raw_ref.sha256.lower()}"),
            episode_id=episode, task_id=task,
            identity_origin=metadata["identity_origin"] if metadata else "NATIVE" if native_id and manifest.get("run_id") else "DERIVED",
            dataset_id=str(lineage.get("dataset_id") or lineage.get("name") or "UNKNOWN"),
            usage_role=usage, source_split=source_split,
            lineage_sha256=lineage_refs[0].sha256 if lineage_refs else None,
            record_sha256=record_hash, raw_record=record, messages=messages,
            source_refs=[raw_ref.model_copy(update={"record_index": index}), *manifest_refs, *lineage_refs, *sidecar_refs], versions=versions,
            guard_mode=metadata["guard_mode"] if metadata else "ENFORCE" if format_name == "stateful" else record.get("guard_mode", manifest.get("guard_mode", "UNKNOWN")),
            business_state={k: record[k] for k in ("users", "orders", "products", "plans", "locked_orders") if k in record},
            environment_view=environment, controller_events=events, completion=completion,
            training_binding={k: record.get(k) for k in ("group_id", "sample_id", "update_id")},
            outcome_reward=reward, findings=findings,
        ))
    if task_id and not any(str(r.get("task_id") or task_id) == task_id for r in records):
        raise ValueError("Requested task is absent")
    return output
