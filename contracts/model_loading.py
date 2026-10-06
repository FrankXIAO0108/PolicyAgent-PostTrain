"""Read-only compatibility for Qwen3 default RoPE config saved by Transformers 5."""
import json
import math
from pathlib import Path


def load_model_config(path, factory):
    raw = json.loads((Path(path) / "config.json").read_text(encoding="utf-8-sig"))
    config = factory.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    saved = raw.get("rope_parameters")
    receipt = {"saved_rope_parameters": saved, "compatibility_applied": False}
    if saved is not None and raw.get("model_type") == "qwen3":
        if (not isinstance(saved, dict) or set(saved) != {"rope_type", "rope_theta"}
                or saved["rope_type"] != "default" or isinstance(saved["rope_theta"], bool)
                or not isinstance(saved["rope_theta"], (int, float))
                or not math.isfinite(saved["rope_theta"]) or saved["rope_theta"] <= 0):
            raise ValueError("Unaudited Qwen3 RoPE migration; do not silently use defaults")
        if "rope_theta" in raw and raw["rope_theta"] != saved["rope_theta"]:
            raise ValueError("Conflicting saved RoPE parameters")
        if hasattr(config, "rope_theta"):
            receipt["loader_default_rope_theta"] = config.rope_theta
            config.rope_theta = saved["rope_theta"]
            config.rope_scaling = None
            receipt["compatibility_applied"] = True
            receipt["effective_rope_theta"] = config.rope_theta
        else:
            if getattr(config, "rope_parameters", None) != saved:
                raise ValueError("Loaded RoPE configuration differs from saved checkpoint")
            receipt["effective_rope_theta"] = config.rope_parameters["rope_theta"]
    else:
        receipt["effective_rope_theta"] = getattr(config, "rope_theta", None)
    return config, receipt
