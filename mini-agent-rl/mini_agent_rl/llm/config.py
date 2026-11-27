"""Strict local model configuration; CUDA execution requires separate opt-in."""
import math
from pathlib import Path


def validate(config):
    keys = {"backend", "model_path", "device", "seed", "updates", "group_size", "max_steps",
            "max_new_tokens_per_turn", "max_completion_tokens", "max_context_tokens", "temperature",
            "learning_rate", "beta", "clip_epsilon", "max_grad_norm", "micro_batch_size"}
    if (not keys <= set(config) or set(config) - keys - {"cache_mode", "profile_gpu"}
            or config["backend"] != "hf_causal_lm" or config["device"] not in ("cpu", "cuda:0")):
        raise ValueError("Expected explicit hf_causal_lm config with device=cpu or cuda:0")
    if type(config.get("profile_gpu", False)) is not bool:
        raise ValueError("profile_gpu must be a boolean")
    if config.get("profile_gpu", False) and config["device"] == "cpu":
        raise ValueError("profile_gpu requires device=cuda:0")
    if config.get("cache_mode", "none") not in ("none", "turn", "trajectory"):
        raise ValueError("cache_mode must be none, turn or trajectory")
    if not isinstance(config["model_path"], str) or not Path(config["model_path"]).is_dir():
        raise ValueError("model_path must be an existing local directory; downloads are disabled")
    for key in ("seed", "updates", "group_size", "max_steps", "max_new_tokens_per_turn",
                "max_completion_tokens", "max_context_tokens", "micro_batch_size"):
        if type(config[key]) is not int or config[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}")
    if config["group_size"] < 2 or config["micro_batch_size"] != 1:
        raise ValueError("Require group_size >= 2 and micro_batch_size=1")
    for key in ("temperature", "learning_rate", "beta", "clip_epsilon", "max_grad_norm"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]):
            raise ValueError(f"Invalid {key}")
    if min(config["temperature"], config["learning_rate"], config["max_grad_norm"]) <= 0:
        raise ValueError("Temperature, learning rate and gradient bound must be positive")
    if config["beta"] < 0 or not 0 < config["clip_epsilon"] < 1:
        raise ValueError("Invalid KL/clipping coefficients")
    if config["max_new_tokens_per_turn"] > config["max_completion_tokens"]:
        raise ValueError("Turn budget exceeds completion budget")


def authorize_device(config, *, allow_gpu=False):
    """Check permission before importing/probing CUDA or loading model files."""
    if config["device"] != "cpu" and not allow_gpu:
        raise ValueError("CUDA execution requires explicit --allow-gpu")
