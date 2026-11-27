"""Opt-in observational training sidecars. Never reward or eligibility authority."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

from contracts.json_io import canonical_json_sha256


SCHEMA = "retail-training-harness-trace-v1"


def trace_config(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"run_id", "path"}:
        raise ValueError("harness_trace requires exactly run_id and path")
    if not isinstance(value["run_id"], str) or not value["run_id"].strip():
        raise ValueError("harness_trace run_id must be nonempty")
    if not isinstance(value["path"], (str, Path)) or not str(value["path"]).strip():
        raise ValueError("harness_trace path must be nonempty")
    return {"run_id": value["run_id"], "path": Path(value["path"]).expanduser().resolve()}


def capture_generation(*, generation_batch_index, batch_row_index, observed_optimizer_step,
                       prompt_token_ids, completion_token_ids, model_observation_mask,
                       trainer_messages):
    for name, value in (("generation_batch_index", generation_batch_index), ("batch_row_index", batch_row_index)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be an observed nonnegative integer")
    if observed_optimizer_step is not None and (type(observed_optimizer_step) is not int or observed_optimizer_step < 0):
        raise ValueError("observed_optimizer_step must be observed or None")
    for value in (prompt_token_ids, completion_token_ids):
        if not isinstance(value, list) or any(type(token) is not int or token < 0 for token in value):
            raise ValueError("Observed token IDs must be integer lists")
    if model_observation_mask is not None:
        if (not isinstance(model_observation_mask, list) or len(model_observation_mask) != len(completion_token_ids)
                or any(type(item) not in {int, bool} or item not in {0, 1} for item in model_observation_mask)):
            raise ValueError("Observed model/observation mask must match completion IDs")
    if not isinstance(trainer_messages, list) or any(not isinstance(m, dict) for m in trainer_messages):
        raise ValueError("trainer_messages must be the observed message list")
    generation = deepcopy({
        "status": "CAPTURED", "source": "GUARDED_TRL_GENERATE_OUTPUT",
        "prompt_token_ids": prompt_token_ids, "completion_token_ids": completion_token_ids,
        "model_observation_mask": model_observation_mask,
        "model_observation_mask_status": "CAPTURED" if model_observation_mask is not None else "UNKNOWN",
        "mask_semantics": "1=model-generated token; 0=observation/template suffix; not final optimizer loss mask",
        "final_loss_mask": None, "final_loss_mask_reason": "NOT_OBSERVED_AT_GENERATION_BOUNDARY",
        "trainer_messages": trainer_messages,
    })
    generation["content_sha256"] = canonical_json_sha256(generation)
    return {"generation": generation, "training_binding": {
        "generation_batch_index": generation_batch_index, "batch_row_index": batch_row_index,
        "batch_row_scope": "GENERATION_BATCH_NOT_GRPO_GROUP",
        "observed_optimizer_step": observed_optimizer_step,
        "optimizer_step_semantics": "Trainer global_step observed at generation; not an update completion receipt",
        "group_id": None, "group_id_reason": "EXACT_GRPO_GROUP_NOT_CAPTURED",
        "update_id": None, "update_id_reason": "COMPLETED_OPTIMIZER_UPDATE_NOT_CAPTURED",
    }}


def unknown_generation():
    return {"generation": {"status": "UNKNOWN", "reason": "NO_GUARDED_GENERATION_BOUNDING",
                           "prompt_token_ids": None, "completion_token_ids": None,
                           "model_observation_mask": None, "final_loss_mask": None,
                           "trainer_messages": None},
            "training_binding": {"generation_batch_index": None, "batch_row_index": None,
                                 "observed_optimizer_step": None, "group_id": None,
                                 "group_id_reason": "EXACT_GRPO_GROUP_NOT_CAPTURED", "update_id": None,
                                 "update_id_reason": "COMPLETED_OPTIMIZER_UPDATE_NOT_CAPTURED"}}


def _line_ref(path, start, end, record):
    path = Path(path).resolve()
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("Native record offset is unavailable")
    with path.open("rb") as stream:
        stream.seek(start)
        content = stream.read(end - start)
    if len(content) != end - start:
        raise ValueError("Native record range is incomplete")
    actual = json.loads(content)
    expected_hash = canonical_json_sha256(record)
    if canonical_json_sha256(actual) != expected_hash:
        raise ValueError("Native record content differs from its trace binding")
    return {"path": str(path), "byte_offset": start, "byte_length": end - start,
            "sha256": hashlib.sha256(content).hexdigest().upper(), "record_sha256": expected_hash}


def append_training_trace(config, *, episode_id, task_id, user_seed, generation,
                          legacy_records, outcome, reward):
    """Append after native persistence; caller handles only this observer's errors."""
    path = Path(config["path"]).resolve()
    if any(path == Path(binding[0]).resolve() for binding in legacy_records.values()):
        raise ValueError("Training trace path aliases a native evidence file")
    refs = {name: _line_ref(*binding) for name, binding in legacy_records.items()}
    row = {"schema_version": SCHEMA, "run_id": config["run_id"], "episode_id": episode_id,
           "task_id": str(task_id), "user_seed": user_seed, "guard_mode": "AUDIT",
           "outcome": outcome, "reward": deepcopy(reward),
           **deepcopy(generation if generation is not None else unknown_generation()),
           "legacy_refs": refs, "trace_is_training_authority": False}
    row["trace_sha256"] = canonical_json_sha256(row)
    encoded = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(encoded)
