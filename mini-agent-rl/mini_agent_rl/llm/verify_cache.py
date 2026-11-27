"""Three-mode tiny-model CPU parity, work counters and one diagnostic update/mode.

This is not a GPU or throughput benchmark. Large models are deliberately refused.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
import transformers

from ..contracts import Task
from ..controller import source_hashes, write_json
from ..observability import Events
from .cache import CACHE_MODES
from .config import validate
from .learner import CausalGRPOLearner
from .model import LocalCausalLM
from .rollout import LMRolloutWorker


def compare(config, output):
    validate(config)
    if config["device"] != "cpu":
        raise ValueError("verify-cache is a CPU-only diagnostic")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tolerances = {"logprob_atol": 1e-4, "loss_atol": 1e-6, "gradient_atol": 1e-6, "parameter_atol": 1e-5}
    write_json(output / "manifest.json", {
        "scope": "CPU_TINY_CACHE_PARITY_NOT_SPEEDUP_BENCHMARK", "command": sys.argv, "config": config,
        "sources_sha256": source_hashes(), "torch": torch.__version__, "transformers": transformers.__version__,
        "tolerances": tolerances, "max_model_parameters": 1_000_000, "gpu": False, "paid_api": False,
        "modes": list(CACHE_MODES), "updates_per_mode": 1,
    })
    reference_rows = reference_gradients = reference_parameters = None
    reference_loss = reference_policy = None
    results = {}
    try:
        for mode in CACHE_MODES:
            directory = output / mode
            directory.mkdir()
            effective = {**config, "cache_mode": mode}
            write_json(directory / "effective_config.json", effective)
            backend = LocalCausalLM(effective)
            parameter_count = sum(p.numel() for p in backend.actor.parameters())
            if parameter_count > 1_000_000:
                raise ValueError("verify-cache is limited to tiny CPU models; use llm --sample-only for larger models")
            if reference_policy is None:
                reference_policy = backend.snapshot
            elif backend.snapshot != reference_policy:
                raise ValueError("Comparison initial policies differ")
            events = Events(directory / "events.jsonl")
            raw = Events(directory / "trajectories.jsonl")
            worker = LMRolloutWorker(backend, events)
            rng = random.Random(config["seed"])
            groups = []
            # All sampling uses the frozen initial policy; the diagnostic
            # optimizer step comes AFTER the entire sampling workload.
            for index in range(config["updates"]):
                task = Task(f"arithmetic-{index}", rng.randrange(2**31), "Look up two numbers, add, then submit.")
                seeds = [rng.randrange(2**31) for _ in range(config["group_size"])]
                events.emit("task_scheduled", task=asdict(task), seeds=seeds)
                with events.span("rollout_group", group_index=index):
                    groups.append(worker.collect_group(task, f"g{index}", seeds,
                                                       on_candidate=lambda row: raw.emit("candidate", **asdict(row))))
            rows = [r for group in groups for r in group.trajectories]
            max_logprob_error = 0.
            if reference_rows is None:
                reference_rows = rows
            else:
                for expected, actual in zip(reference_rows, rows, strict=True):
                    for key in ("prompt_token_ids", "token_ids", "model_mask", "reward", "stop_reason", "seed"):
                        if getattr(expected, key) != getattr(actual, key):
                            raise AssertionError(f"Sample mismatch: {mode}/{actual.sample_id}/{key}")
                    max_logprob_error = max(max_logprob_error, *(abs(a - b) for a, b in zip(
                        expected.behavior_logprobs, actual.behavior_logprobs, strict=True)))
            learner = CausalGRPOLearner(backend, events)
            update = learner.update(groups[0])
            write_json(directory / "diagnostic_update.json", update)
            gradients = {name: p.grad.detach().clone() for name, p in backend.actor.named_parameters() if p.grad is not None}
            parameters = {name: p.detach().clone() for name, p in backend.actor.named_parameters()}
            gradient_error = parameter_error = loss_error = 0.
            if reference_gradients is None:
                reference_gradients, reference_parameters, reference_loss = gradients, parameters, update["loss"]
            else:
                if set(gradients) != set(reference_gradients) or set(parameters) != set(reference_parameters):
                    raise AssertionError("Parameter/gradient topology changed")
                gradient_error = max((gradients[k] - reference_gradients[k]).abs().max().item() for k in gradients)
                parameter_error = max((parameters[k] - reference_parameters[k]).abs().max().item() for k in parameters)
                loss_error = abs(update["loss"] - reference_loss)
            errors = {"logprob_atol": max_logprob_error, "loss_atol": loss_error,
                      "gradient_atol": gradient_error, "parameter_atol": parameter_error}
            if any(value > tolerances[key] for key, value in errors.items()):
                raise AssertionError(f"{mode} exceeds numerical tolerance: {errors}")
            caches = [json.loads(line) for line in events.path.read_text().splitlines()
                      if json.loads(line)["event"] == "generation_cache"]
            if backend.active_generation_sessions or not all(row["closed"] for row in caches):
                raise AssertionError("Generation cache leaked")
            results[mode] = {"parameters": parameter_count, "trajectories": len(rows), "outputs_equal": True,
                             "max_errors": errors, "cache_sessions_closed": True,
                             **{key: sum(row[key] for row in caches) for key in (
                                 "forward_calls", "processed_input_tokens", "prefill_input_tokens",
                                 "decode_input_tokens", "cross_turn_reused_tokens")},
                             "peak_kv_tensor_bytes": max(row["peak_kv_tensor_bytes"] for row in caches)}
            del worker, learner, backend
        summary = {"status": "PASSED", "scope": "CPU_TINY_CACHE_PARITY_NOT_SPEEDUP_BENCHMARK",
                   "modes": results, "tolerances": tolerances,
                   "artifacts": {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(output.rglob("*")) if p.is_file()}}
        write_json(output / "summary.json", summary)
        return summary
    except Exception as exc:
        write_json(output / "failure.json", {"status": "FAILED", "exception_type": type(exc).__name__,
                                            "message": str(exc), "completed_modes": results})
        raise
