"""Checkpoint and endpoint contract; standard library only."""
import hashlib
import json
from pathlib import Path


def interaction_protocol(config):
    protocol = config.get("interaction_protocol", "native_retail_chat_v1")
    if not isinstance(protocol, str) or protocol not in {"native_retail_chat_v1", "trl_respond_to_user_v1"}:
        raise ValueError("Unsupported explicit checkpoint interaction protocol")
    return protocol


def checkpoint_config(path):
    from urllib.parse import urlparse
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    allowed = {"model", "api_base", "checkpoint", "expected_sha256", "temperature", "seed", "max_tokens", "timeout", "interaction_protocol", "reliability_harness"}
    if set(value) - allowed:
        raise ValueError("Unknown model config keys; credentials belong in environment variables")
    interaction_protocol(value)
    url = urlparse(value.get("api_base", ""))
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query:
        raise ValueError("api_base must be an HTTP endpoint without embedded credentials or query")
    if not value.get("model") or not 1 <= value.get("max_tokens", 0) <= 32768:
        raise ValueError("Model and bounded max_tokens are required")
    if not 0 < value.get("timeout", 0) <= 120:
        raise ValueError("Explicit request timeout in (0, 120] seconds required")
    receipt = inspect_checkpoint(Path(value["checkpoint"]))
    if receipt["sha256"].upper() != value["expected_sha256"].upper():
        raise ValueError("Checkpoint hash mismatch")
    # Checkpoint path and hash establish local identity; endpoint-to-weights binding remains operator-owned.
    return value, receipt


def inspect_checkpoint(path):
    """Same canonical directory hash as training.dirhash, streamed for multi-GB weights."""
    import struct
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    hasher = hashlib.sha256()
    for item in sorted((p for p in path.rglob("*") if p.is_file()), key=lambda p: p.relative_to(path).as_posix()):
        hasher.update(item.relative_to(path).as_posix().encode())
        hasher.update(b"\0")
        with item.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        hasher.update(b"\0")
    weights = []
    for item in sorted(path.glob("*.safetensors")):
        with item.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 2 <= length <= min(item.stat().st_size - 8, 100_000_000):
                raise ValueError("Invalid safetensors header length")
            header = json.loads(stream.read(length))
        tensors = [t for name, t in header.items() if name != "__metadata__"]
        if not tensors or max(t["data_offsets"][1] for t in tensors) != item.stat().st_size - length - 8:
            raise ValueError("Incomplete tensor payload")
        weights.append({"name": item.name, "bytes": item.stat().st_size, "tensor_count": len(tensors)})
    if not weights:
        raise ValueError("No safetensors weights available")
    return {"path": str(path), "sha256": hasher.hexdigest().upper(), "weights": weights,
            "inference_verified": False, "endpoint_weight_binding": "NOT_VERIFIED"}
