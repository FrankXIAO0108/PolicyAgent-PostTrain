"""Single-writer update-boundary checkpoints. No mid-step/exactly-once GPU claim."""
import json
import os
from pathlib import Path

from .contracts import canonical, digest


def write_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    envelope = {"payload": payload, "sha256": digest(payload)}
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(canonical(envelope) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_checkpoint(path: Path, config_hash: str, sources: dict) -> dict:
    envelope = json.loads(path.read_text(encoding="utf-8"))
    payload = envelope["payload"]
    if digest(payload) != envelope["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    if payload["config_sha256"] != config_hash or payload["sources_sha256"] != sources:
        raise ValueError("Checkpoint config/source mismatch")
    if payload["schema_version"] != "mini-agent-rl-checkpoint-v1":
        raise ValueError("Unsupported checkpoint schema")
    step = payload["completed_updates"]
    if step != payload["learner"]["snapshot"]["version"] or step != payload["next_group"]:
        raise ValueError("Checkpoint optimizer/policy/cursor mismatch")
    if len(set(payload["buffer"]["committed_groups"])) != step:
        raise ValueError("Checkpoint consumed group count mismatch")
    return payload


def restore_rng_state(value):
    return tuple(restore_rng_state(x) for x in value) if isinstance(value, list) else value

