"""Pending model-decision views; proposals are not executed actions or reviewed gold."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

from contracts.provenance import digest, save


def _source_sidecars(source, record):
    """Reject explicit conflicts; declared metadata consistency is not human review."""
    refs, missing, task_lists = [], [], []
    scopes = {"PROJECT_EXTENSION_DEVELOPMENT", "PROJECT_EXTENSION_DEVELOPMENT_NOT_MODEL_BENCHMARK",
              "PROJECT_EXTENSION_SCRIPTED_USER_MODEL_RUN", "ENGINEERING_REGRESSION_NOT_INDEPENDENT_HOLDOUT"}

    def metadata(value):
        if not isinstance(value, dict):
            raise ValueError("Source metadata must be an object")
        marker = value.get("final_holdout")
        if marker is not None and (type(marker) is not bool or marker):
            raise ValueError("Source metadata declares final holdout or invalid holdout status")
        if "usage_role" in value and value["usage_role"] != "DEVELOPMENT":
            raise ValueError("Source metadata has conflicting usage role")
        if "source_split" in value and value["source_split"] != (record.get("source_split") or "UNKNOWN"):
            raise ValueError("Source metadata split conflicts with the episode")
        if "split" in value and value["split"] not in {None, "UNKNOWN"}:
            raise ValueError("Source metadata declares an assigned split")
        if "scope" in value and value["scope"] not in scopes:
            raise ValueError("Source metadata is not a supported extension development scope")
        if "task_id" in value and value["task_id"] != record["task_id"]:
            raise ValueError("Source metadata task identity conflicts with the episode")
        if "task_ids" in value:
            ids = value["task_ids"]
            if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i.startswith("extension:") for i in ids)
                    or len(ids) != len(set(ids)) or record["task_id"] not in ids):
                raise ValueError("Source metadata task coverage conflicts with the episode")
            task_lists.append(ids)
        for key in ("info", "source_data", "config"):
            if value.get(key) is not None:
                metadata(value[key])

    metadata(record)
    if record.get("schema_version") not in {None, "aftersales-episode-v1"}:
        raise ValueError("Unsupported source episode schema")
    for name, role in (("manifest.json", "SOURCE_MANIFEST"), ("lineage.json", "SOURCE_LINEAGE")):
        path = source.parent / name
        if not path.exists():
            missing.append(name)
            continue
        payload = path.read_bytes()
        value = json.loads(payload)
        metadata(value)
        config = value.get("config")
        if isinstance(config, dict):
            if "config_sha256" in value and value["config_sha256"] != digest(config):
                raise ValueError("Source manifest config hash differs")
            if "episodes" in config:
                episodes = config["episodes"]
                if not isinstance(episodes, list) or not all(isinstance(e, dict) and "task_id" in e for e in episodes):
                    raise ValueError("Source protocol has invalid episode identities")
                metadata({"task_ids": [e["task_id"] for e in episodes]})
                for episode in episodes:
                    if episode["task_id"] == record["task_id"]:
                        metadata(episode)
        refs.append({"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(), "role": role,
                     "verification": "DECLARED_METADATA_CONSISTENT_NOT_REVIEWED"})
    if task_lists and any(ids != task_lists[0] for ids in task_lists[1:]):
        raise ValueError("Source sidecars disagree on task identities")
    if task_lists and source.name.endswith(".episode.json") and source.name.split(".")[0].isdigit():
        index = int(source.name.split(".")[0])
        if index >= len(task_lists[0]) or task_lists[0][index] != record["task_id"]:
            raise ValueError("Source file ordinal conflicts with declared task identities")
    return refs, {"status": "DECLARED_METADATA_CONSISTENT" if not missing else "SIDECAR_METADATA_INCOMPLETE",
                  "missing_sidecars": missing, "human_review_verified": False}


def _without_raw_data(message):
    return {k: v for k, v in message.items() if k != "raw_data"}


def _validate_history(messages):
    """History must use the runtime's serial protocol with original result IDs."""
    if not messages or messages[0].get("role") != "user" or messages[-1].get("role") not in {"user", "tool"}:
        raise ValueError("Model input must start with a user and end with an incoming user/tool message")
    pending = None
    seen = set()
    for message in messages:
        role, calls = message.get("role"), message.get("tool_calls") or []
        if pending is not None:
            if role != "tool" or calls or (message.get("id") or message.get("tool_call_id")) != pending:
                raise ValueError("Model input has a non-immediate or incorrectly bound tool result")
            pending = None
            continue
        if role not in {"user", "assistant"}:
            raise ValueError("Model input has an unbound tool result or unexpected role")
        if calls:
            if (role != "assistant" or len(calls) != 1 or (message.get("content") or "").strip() or
                    not calls[0].get("id") or calls[0]["id"] in seen or
                    not isinstance(calls[0].get("arguments"), dict)):
                raise ValueError("Model input violates the serial tool protocol")
            pending = calls[0]["id"]
            seen.add(pending)
    if pending is not None:
        raise ValueError("Model input ends with an unanswered tool call")


def _audit_map(record):
    assistants = [(i, m) for i, m in enumerate(record["messages"]) if m.get("role") == "assistant"]
    audits = [(i, e) for i, e in enumerate(record.get("events", [])) if isinstance(e.get("returned"), dict)]
    if len(assistants) != len(audits):
        raise ValueError("Public assistant turns and controller audits are not one-to-one")
    result = {}
    for (mi, message), (ei, event) in zip(assistants, audits):
        if _without_raw_data(message) != _without_raw_data(event["returned"]):
            raise ValueError("Controller returned message differs from the public conversation")
        result[mi] = (ei, event)
    return result


def _target_problems(output, tools):
    if not isinstance(output, dict) or output.get("role") != "assistant":
        return ["TARGET_NOT_ASSISTANT"]
    calls = output.get("tool_calls") or []
    if calls:
        if (output.get("content") or "").strip():
            return ["MIXED_TEXT_AND_TOOL_TARGET"]
        if len(calls) != 1:
            return ["MULTIPLE_TOOL_TARGETS"]
        call = calls[0]
        names = {t.get("function", {}).get("name") for t in tools}
        if not call.get("id") or call.get("name") not in names or not isinstance(call.get("arguments"), dict):
            return ["INVALID_TOOL_TARGET"]
    elif not (output.get("content") or "").strip():
        return ["EMPTY_TARGET"]
    return []


def _blocked_reasons(call):
    receipt = call.get("backend_receipt") or {}
    reasons = []
    if call.get("error_type") or receipt.get("error_type"):
        reasons.append("MODEL_CALL_ERROR")
    if not call.get("output"):
        reasons.append("MISSING_MODEL_OUTPUT")
    response = receipt.get("response") or {}
    finishes = [response["finish_reason"]] if "finish_reason" in response else []
    finishes += [choice.get("finish_reason") for choice in response.get("choices", [])]
    if any(finish not in {"stop", "tool_calls"} for finish in finishes):
        reasons.append("INCOMPLETE_MODEL_OUTPUT")
    return reasons


def _origin(index, message, audits):
    if message["role"] != "assistant":
        return message["role"].upper()
    event = audits.get(index, (None, {}))[1]
    raw = event.get("raw_model_proposal")
    if isinstance(raw, dict) and _without_raw_data(raw) == _without_raw_data(message):
        return "MODEL"
    if isinstance(raw, dict):
        proposed, returned = raw.get("tool_calls") or [], message.get("tool_calls") or []
        if (len(proposed) == len(returned) == 1 and
                all(proposed[0].get(k) == returned[0].get(k) for k in ("name", "arguments"))):
            if (raw.get("content") or "") == (message.get("content") or ""):
                return "MODEL_TOOL_REISSUED"
            if event.get("narration_suppressed") and not (message.get("content") or "").strip():
                return "MODEL_NORMALIZED"
        return "HOST_TRANSFORMED"
    return "HOST" if event else "UNKNOWN"


def export_decisions(source, output_dir):
    source, output_dir = Path(source).resolve(), Path(output_dir)
    payload = source.read_bytes()
    record = json.loads(payload)
    if (record.get("usage_role") != "DEVELOPMENT" or record.get("final_holdout") or
            record.get("source_split", "UNKNOWN") not in {None, "UNKNOWN"} or
            record.get("split") not in {None, "UNKNOWN"}):
        raise ValueError("Only unassigned development evidence can enter decision export")
    source_refs, source_metadata = _source_sidecars(source, record)
    calls = record.get("model_calls")
    if not isinstance(calls, list) or not calls:
        raise ValueError("Recorded model calls are required")
    if (record.get("inference_mode") == "RECORDED_REPLAY" or any(
            (c.get("backend_receipt") or {}).get("backend") == "recorded_replay" for c in calls)):
        raise ValueError("Recorded replay is not a new model decision source")
    if record.get("input_protocol") not in {None, "native"} or any(
            (c.get("backend_receipt") or {}).get("input_protocol") not in {None, "native"} for c in calls):
        raise ValueError("Non-native model input protocols require a separate decision exporter")
    if not str(record.get("task_id", "")).startswith("extension:") or record.get("variant") != "controlled":
        raise ValueError("Decision export requires controlled project extension evidence")
    if record.get("cost", {}).get("model_calls") != len(calls):
        raise ValueError("Recorded model call count differs; calls may be missing")
    audits = _audit_map(record)
    source_hash = hashlib.sha256(payload).hexdigest()
    groups = [f"episode:{record['episode_id']}"]
    for plural, singular in (("users", "user"), ("orders", "order"), ("products", "product")):
        groups.extend(f"{singular}:{key}" for key in sorted(record["initial_state"].get(plural, {})))
    entries, samples, bound_events = [], {}, set()
    previous_prefix = -1
    for index, call in enumerate(calls):
        messages, tools, raw = call.get("messages"), call.get("tools"), call.get("output")
        if (not isinstance(messages, list) or len(messages) < 2 or messages[0].get("role") != "system" or
                messages[0].get("content") != record["system_policy"] or messages[0].get("tool_calls") or
                any(m.get("role") == "system" for m in messages[1:])):
            raise ValueError(f"Call {index}: model input requires the exact single system prefix")
        history = messages[1:]
        prefix = len(history)
        if (prefix <= previous_prefix or prefix > len(record["messages"]) or
                [_without_raw_data(m) for m in history] !=
                [_without_raw_data(m) for m in record["messages"][:prefix]]):
            raise ValueError(f"Call {index}: model input does not match the public conversation prefix")
        _validate_history(history)
        if (tools != record["tools"] or call.get("model") != record["model"] or
                call.get("sampling") != record["sampling"]):
            raise ValueError(f"Call {index}: tools/model/sampling differs from the source episode")
        previous_prefix = prefix
        ei, event = audits.get(prefix, (None, {}))
        if raw and event:
            if not isinstance(event.get("raw_model_proposal"), dict) or _without_raw_data(raw) != _without_raw_data(event["raw_model_proposal"]):
                raise ValueError(f"Call {index}: raw output differs from the controller's original proposal")
            bound_events.add(ei)
        reasons = _blocked_reasons(call)
        if raw and not event:
            reasons.append("MISSING_CONTROLLER_EVENT")
        status = "BLOCKED" if reasons else "PENDING_REVIEW"
        if not reasons:
            reasons = _target_problems(raw, tools)
            if reasons:
                status = "NEEDS_CORRECTION"
        hashes = {"input_sha256": digest(messages), "output_sha256": digest(raw) if raw is not None else None,
                  "tools_sha256": digest(tools)}
        intervention = {"event_index": ei, "decision": event.get("decision"),
                        "returned_sha256": digest(event["returned"]) if event else None,
                        "narration_suppressed": bool(event.get("narration_suppressed")),
                        "text_proposal_converted": bool(event.get("text_proposal_converted"))}
        entry = {"model_call_index": index, "status": status, "reasons": reasons,
                 "public_prefix_length": prefix, "event_index": ei, "host_intervention": intervention, **hashes}
        if status == "PENDING_REVIEW":
            sample_messages = [deepcopy(m) | {"loss_mask": 0, "origin": _origin(i, m, audits)}
                               for i, m in enumerate(history)]
            sample_messages.append(deepcopy(raw) | {"loss_mask": 1, "origin": "MODEL"})
            row = {"schema_version": "aftersales-model-decision-v1", "candidate_id": f"{record['episode_id']}:model-call:{index}",
                   "task_id": record["task_id"], "episode_id": record["episode_id"], "source_path": str(source),
                   "source_sha256": source_hash, "model_call_index": index, "source_split": "UNKNOWN",
                   "usage_role": "DEVELOPMENT", "split": None, "status": "PENDING_REVIEW",
                   "sft_release_allowed": False, "training_release_allowed": False,
                   "representation": "MODEL_PROPOSAL_NOT_EXECUTED_ACTION", "group_ids": groups,
                   "tool_arguments_format": "object",
                   "system_policy": record["system_policy"], "messages": sample_messages, "tools": deepcopy(tools),
                   "raw_model_output": deepcopy(raw), "model": call["model"], "sampling": deepcopy(call["sampling"]),
                   "backend": (call.get("backend_receipt") or {}).get("backend", "UNVERIFIED_RECORDED_BACKEND"),
                   "host_intervention": intervention, **hashes}
            samples[index] = row
            entry["sample_path"] = f"{index}.decision.json"
        entries.append(entry)
    required_events = {ei for ei, event in audits.values() if event.get("raw_model_proposal") is not None}
    if required_events != bound_events:
        raise ValueError("Controller proposals are not fully covered by recorded model calls")
    output_dir.mkdir(parents=True, exist_ok=False)
    for entry in entries:
        if "sample_path" in entry:
            path = output_dir / entry["sample_path"]
            save(path, samples[entry["model_call_index"]])
            entry["sample_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {"schema_version": "aftersales-decision-index-v1", "source_path": str(source), "source_sha256": source_hash,
              "task_id": record["task_id"], "episode_id": record["episode_id"], "group_ids": groups,
              "usage_role": "DEVELOPMENT", "source_split": "UNKNOWN", "split": None,
              "status": "PENDING_REVIEW", "sft_release_allowed": False, "training_release_allowed": False,
              "model_call_count": len(calls), "pending_count": len(samples),
              "blocked_count": sum(e["status"] == "BLOCKED" for e in entries),
              "needs_correction_count": sum(e["status"] == "NEEDS_CORRECTION" for e in entries), "decisions": entries}
    report["export_code_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in (Path(__file__), Path(__file__).with_name("cli.py"))}
    report["reproduction_command"] = [sys.executable, "-m", "posttrain.cli", "export-decisions",
                                      "--source", str(source), "--output-dir", str(output_dir.resolve())]
    report["source_refs"] = source_refs
    report["source_metadata_verification"] = source_metadata
    save(output_dir / "index.json", report)
    return report
