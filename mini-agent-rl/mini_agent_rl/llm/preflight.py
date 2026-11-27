"""Standard-library metadata inspection. No torch import, tensors or GPU probe."""
import hashlib
import json
import math
from pathlib import Path

from ..contracts import digest
from .config import validate


def weight_headers(root):
    index = root / "model.safetensors.index.json"
    single = root / "model.safetensors"
    mapping = None
    if index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid safetensors index")
        names = sorted(set(mapping.values()))
    elif single.is_file():
        names = [single.name]
    else:
        raise ValueError("Expected model.safetensors or model.safetensors.index.json")
    seen, records = {}, []
    for name in names:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Missing or out-of-directory model shard")
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            length = int.from_bytes(length_bytes, "little")
            if len(length_bytes) != 8 or not 2 <= length <= min(16 * 1024**2, path.stat().st_size - 8):
                raise ValueError("Invalid or oversized safetensors header")
            raw = stream.read(length)
        header = json.loads(raw)
        count = 0
        for key, value in header.items():
            if key == "__metadata__":
                continue
            shape = value["shape"]
            offsets = value["data_offsets"]
            if (not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)
                    or len(offsets) != 2 or any(type(n) is not int for n in offsets)
                    or not 0 <= offsets[0] <= offsets[1] <= path.stat().st_size - 8 - length):
                raise ValueError("Invalid tensor shape/offsets")
            if key in seen:
                raise ValueError("Duplicate tensor across shards")
            if mapping is not None and mapping.get(key) != name:
                raise ValueError("Tensor/index mismatch")
            seen[key] = name
            count += math.prod(shape)
        records.append({"file": name, "header_sha256": hashlib.sha256(raw).hexdigest(),
                        "file_bytes": path.stat().st_size, "stored_tensor_elements": count})
    if mapping is not None and set(seen) != set(mapping):
        raise ValueError("Missing tensors from shard index")
    return records


def inspect_local(config):
    validate(config)
    root = Path(config["model_path"]).resolve()
    metadata = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if not (root / "tokenizer.json").is_file():
        raise ValueError("Preflight requires a local fast tokenizer.json")
    limit = metadata.get("max_position_embeddings", metadata.get("n_positions"))
    if limit is not None and config["max_context_tokens"] > limit:
        raise ValueError("Configured context exceeds model capacity")
    headers = weight_headers(root)
    elements = sum(row["stored_tensor_elements"] for row in headers)
    return {
        "status": "METADATA_CHECKED_NOT_EXECUTION_VALIDATED", "config_sha256": digest(config),
        "model_path": str(root), "device_requested": config["device"], "dtype": "float32",
        "cache_mode": config.get("cache_mode", "none"), "profile_gpu": config.get("profile_gpu", False),
        "model_type": metadata.get("model_type"), "native_context_limit": limit, "weight_headers": headers,
        "stored_tensor_elements": elements,
        "fp32_storage_estimate_bytes": {
            "sampling_actor": 4 * elements,
            "training_actor_reference_grad_two_adam_moments": 20 * elements},
        "budget": {"groups": config["updates"], "trajectories": config["updates"] * config["group_size"],
                   "max_sampled_tokens_upper_bound": config["updates"] * config["group_size"] *
                   min(config["max_completion_tokens"], config["max_steps"] * config["max_new_tokens_per_turn"]),
                   "paid_api_cost": 0, "gpu_time_and_rental_cost": "NOT_MEASURED"},
        "limitations": [
            "Storage estimate uses serialized elements, not exact trainable parameter count (aliases/buffers may differ).",
            "Excludes activations, logits, KV, temporary allocations and allocator fragmentation; not a fit guarantee.",
            "Only headers are hashed; this is not full weight integrity or model/tokenizer compatibility validation.",
            "Tool protocol, behavior logprobs, CUDA availability and hardware memory have NOT been tested."],
        "executed_model": False, "queried_cuda": False, "network": False,
    }
