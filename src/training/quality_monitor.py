"""Opt-in live metric/evidence journal; no semantic auto-judge or reward edits."""

import hashlib
import json
from pathlib import Path

from src.analysis.rl_quality_checks import training_log_summary


def prefix_binding(path):
    if not path.exists():
        return None
    payload = path.read_bytes()
    return {
        "path": path.name,
        "prefix_bytes": len(payload),
        "prefix_sha256": hashlib.sha256(payload).hexdigest(),
        "rows": sum(bool(line.strip()) for line in payload.splitlines()),
    }


def make_quality_monitor(config, output_dir):
    from transformers import TrainerCallback

    if config != {"version": "rl-quality-monitor-v1", "review_every_steps": 5}:
        raise ValueError("Unsupported quality monitoring configuration")
    output_dir = Path(output_dir)

    class QualityMonitor(TrainerCallback):
        def __init__(self):
            self.history = []

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or not any(
                k in logs for k in ("reward", "loss", "grad_norm", "kl")
            ):
                return control
            self.history.append(dict(logs, step=state.global_step))
            report = training_log_summary(self.history)
            event = {
                "step": state.global_step,
                "summary": report,
                "review_due": state.global_step > 0
                and state.global_step % config["review_every_steps"] == 0,
                "raw_binding": prefix_binding(output_dir / "raw_rollouts.jsonl"),
                "evidence_binding": prefix_binding(
                    output_dir / "rollout_evidence.jsonl"
                ),
            }
            with (output_dir / "quality_monitor.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            if report["stop_required"]:
                raise FloatingPointError("NONFINITE_TRAINING_MONITOR_VALUE")
            return control

    return QualityMonitor()
