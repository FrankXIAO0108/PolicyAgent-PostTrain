"""Atomic directory commit for local model/reference/optimizer and data progress."""
import hashlib
import json
import os
from pathlib import Path

from safetensors.torch import load_model, save_model
import torch
import transformers

from ..contracts import canonical, digest
from .model import weight_hash


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, backend, learner, metadata):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.mkdir(parents=True, exist_ok=False)
    save_model(backend.actor, temporary / "actor.safetensors")
    save_model(backend.reference, temporary / "reference.safetensors")
    rng = {"torch_rng_state": torch.get_rng_state()}
    if backend.device.type == "cuda":
        rng["cuda_rng_state"] = torch.cuda.get_rng_state(backend.device)
    torch.save({"optimizer": learner.optimizer.state_dict(), **rng}, temporary / "optimizer.pt")
    payload = {**metadata, "schema_version": "mini-agent-rl-lm-checkpoint-v1",
               "input_model_sha256": backend.input_sha256, "tokenizer_sha256": backend.tokenizer_sha256,
               "reference_sha256": backend.reference_sha256, "actor_sha256": weight_hash(backend.actor),
               "policy_version": backend.version, "torch": torch.__version__, "transformers": transformers.__version__,
               "device": str(backend.device), "dtype": "float32",
               "files": {name: sha(temporary / name) for name in (
                   "actor.safetensors", "reference.safetensors", "optimizer.pt")}}
    manifest = temporary / "manifest.json"
    manifest.write_text(canonical({"payload": payload, "sha256": digest(payload)}) + "\n", encoding="utf-8")
    for file in temporary.iterdir():
        with file.open("rb+") as stream:
            os.fsync(stream.fileno())
    os.replace(temporary, path)


def inspect(path, config_hash, sources):
    path = Path(path)
    if path.name.endswith(".tmp"):
        raise ValueError("Uncommitted checkpoint directory")
    envelope = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    data = envelope["payload"]
    if digest(data) != envelope["sha256"] or data["schema_version"] != "mini-agent-rl-lm-checkpoint-v1":
        raise ValueError("Checkpoint checksum/schema mismatch")
    if data["config_sha256"] != config_hash or data["sources_sha256"] != sources:
        raise ValueError("Checkpoint config/source mismatch")
    if data["torch"] != torch.__version__ or data["transformers"] != transformers.__version__:
        raise ValueError("Checkpoint dependency mismatch")
    if set(data["files"]) != {"actor.safetensors", "reference.safetensors", "optimizer.pt"}:
        raise ValueError("Unexpected checkpoint files")
    for name, expected in data["files"].items():
        if sha(path / name) != expected:
            raise ValueError(f"Checkpoint artifact changed: {name}")
    if data["policy_version"] != data["completed_updates"] or data["next_group"] != data["completed_updates"]:
        raise ValueError("Checkpoint version/data cursor mismatch")
    return data


def restore(path, data, backend, learner):
    path = Path(path)
    backend.invalidate_generation_sessions("checkpoint_restore")
    if data.get("device") != str(backend.device) or data.get("dtype") != "float32":
        raise ValueError("Checkpoint device/dtype mismatch")
    if (data["input_model_sha256"] != backend.input_sha256 or data["tokenizer_sha256"] != backend.tokenizer_sha256
            or data["reference_sha256"] != backend.reference_sha256):
        raise ValueError("Checkpoint initial model/tokenizer/reference mismatch")
    load_model(backend.actor, path / "actor.safetensors", strict=True)
    load_model(backend.reference, path / "reference.safetensors", strict=True)
    if weight_hash(backend.actor) != data["actor_sha256"] or weight_hash(backend.reference) != data["reference_sha256"]:
        raise ValueError("Restored weights mismatch")
    saved = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
    if saved["optimizer"]["param_groups"] != learner.optimizer.state_dict()["param_groups"]:
        raise ValueError("Optimizer hyperparameter contract changed")
    for state in saved["optimizer"]["state"].values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all()):
                raise ValueError("Nonfinite optimizer state")
    learner.optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng_state"])
    if backend.device.type == "cuda":
        if "cuda_rng_state" not in saved:
            raise ValueError("Missing CUDA RNG state")
        torch.cuda.set_rng_state(saved["cuda_rng_state"], backend.device)
    backend.version = data["policy_version"]
    backend.snapshot = backend.make_snapshot()
