"""Bounded real checkpoint smoke, offline CPU only; no training or paid APIs."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from contracts.model import inspect_checkpoint, interaction_protocol
from contracts.provenance import ROOT, provenance, save
from agent.local_backend import LocalCheckpointProposer
from agent.protocol_adapter import adapt_checkpoint_backend
from evaluation.regression import model_batch


def run(config_path, output):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    protocol = interaction_protocol(config)
    if (config.get("scope") != "PROJECT_EXTENSION_DEVELOPMENT" or
            config.get("variants") != ["baseline", "controlled"] or config.get("temperature") != 0.0 or
            not 1 <= config.get("suite_timeout", 0) <= 600):
        raise ValueError("Require paired development variants, greedy sampling and bounded suite time")
    manifest = provenance(config)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "manifest.json", manifest)
    checkpoint = (ROOT / config["checkpoint"]).resolve()
    binding = inspect_checkpoint(checkpoint)
    save(output / "checkpoint.json", binding)
    if binding["sha256"] != config["expected_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    memory = json.loads(subprocess.check_output([config["inference_python"], "-c",
        "import psutil,json; print(json.dumps({'available':psutil.virtual_memory().available}))"], text=True))
    save(output / "resources.json", memory)
    if memory["available"] < sum(w["bytes"] for w in binding["weights"]) * 1.25:
        status = {"status": "BLOCKED_LOCAL_MEMORY", "inference_started": False}
        save(output / "status.json", status)
        return status
    started = time.monotonic()
    results = []
    errors = []
    # Each variant gets its own process and equal wall budget, including loading.
    budget = config["suite_timeout"] / len(config["variants"])
    for variant in config["variants"]:
        deadline = time.monotonic() + budget
        try:
            with LocalCheckpointProposer(python=config["inference_python"], checkpoint=checkpoint,
                    output_dir=output / ("worker-" + variant), timeout=config["request_timeout"],
                    load_timeout=min(180, budget), max_tokens=config["max_tokens"],
                    context_limit=config["context_limit"], threads=config["threads"],
                    output_format=config.get("output_format", "unconstrained")) as backend:
                save(output / (variant + "_worker_metadata.json"), backend.metadata)
                proposer = adapt_checkpoint_backend(backend, config)
                def bounded(**kwargs):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Variant time budget exceeded")
                    backend.timeout = min(config["request_timeout"], remaining)
                    try:
                        return proposer(**kwargs)
                    finally:
                        bounded.last_receipt = proposer.last_receipt
                if protocol != "native_retail_chat_v1":
                    bounded.input_protocol = protocol
                results.append(model_batch(config, {"model": "local/" + checkpoint.name,
                    "seed": config["seed"], "temperature": config["temperature"]}, binding,
                    output / variant, variant=variant, proposer=bounded))
        except Exception as exc:
            errors.append({"variant": variant, "error_type": type(exc).__name__})
    complete = len(results) == len(config["variants"]) and not errors and not any(r["runtime_errors"] for r in results)
    status = {"status": "COMPLETED" if complete else "INCOMPLETE", "results": results, "errors": errors,
              "requested_variants": config["variants"], "seconds_per_variant": budget,
              "elapsed_seconds": time.monotonic() - started,
              "scope": "LOCAL_CPU_DEVELOPMENT_SMOKE", "external_api_calls": 0}
    save(output / "status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/aftersales_local_smoke_v1.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.config, args.output_dir)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir)}, ensure_ascii=False))
    return 0 if result["status"] == "COMPLETED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
