"""Bounded actual-weight evaluation through the existing Agent and protocol adapter."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

from contracts.model import inspect_checkpoint
from contracts.provenance import ROOT, provenance, save


class BudgetedProposer:
    def __init__(self, backend, limit, deadline):
        self.backend, self.limit, self.deadline = backend, limit, deadline
        self.calls = 0
        self.last_receipt = None

    def __call__(self, **kwargs):
        self.last_receipt = None
        if self.calls >= self.limit or time.monotonic() >= self.deadline:
            raise TimeoutError("Frozen evaluation decision/time budget exhausted")
        self.calls += 1
        try:
            return self.backend(**kwargs)
        finally:
            self.last_receipt = deepcopy(getattr(self.backend, "last_receipt", None))


def expand(protocol, repeats):
    if not isinstance(repeats, int) or not 1 <= repeats <= 4:
        raise ValueError("Repeats must be in [1,4]")
    value = deepcopy(protocol)
    value["episodes"] = [deepcopy(e) | {"task_id": f"{e['task_id']}:repeat{r}"}
                         for r in range(repeats) for e in protocol["episodes"]]
    return value


def run(config_path, output, checkpoint, inference_python):
    from agent.local_backend import LocalCheckpointProposer
    from agent.protocol_adapter import adapt_checkpoint_backend
    from evaluation.regression import model_batch
    from loguru import logger
    logger.disable("tau2")
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if config["device"] != "cuda" or config["interaction_protocol"] != "trl_respond_to_user_v1":
        raise ValueError("This run requires CUDA and the declared training dialogue protocol")
    if not 1 <= config["max_model_calls"] <= 96 or not 1 <= config["suite_timeout"] <= 5400:
        raise ValueError("Evaluation exceeds the scoped runtime budget")
    protocol = expand(json.loads((ROOT / config["protocol"]).read_text(encoding="utf-8-sig")), config["repeats"])
    output.mkdir(parents=True, exist_ok=False)
    binding = inspect_checkpoint(checkpoint)
    save(output / "checkpoint.json", binding)
    if binding["sha256"] != config["expected_sha256"]:
        raise ValueError("Checkpoint hash mismatch; inference not started")
    save(output / "manifest.json", provenance(config | {"expanded_protocol": protocol}) | {
        "command_argv": sys.argv, "checkpoint_binding": binding,
        "scope": "QWEN_ACTUAL_CHECKPOINT_EXTENSION_DEVELOPMENT_REEVALUATION",
        "comparison_to_base_or_sft": False, "training_release_allowed": False,
        "sampling": "Greedy decoding; repeated runs are not independent stochastic samples"})
    status = {"status": "STARTING", "weights_loaded": False, "model_calls": 0,
              "completed_model_outputs": 0, "external_api_calls": 0}
    bounded = None
    try:
        with LocalCheckpointProposer(python=inference_python, checkpoint=checkpoint,
                output_dir=output / "worker", device="cuda", threads=4,
                max_tokens=config["max_tokens"], context_limit=config["context_limit"],
                timeout=config["request_timeout"], load_timeout=180,
                output_format=config.get("output_format", "unconstrained")) as backend:
            save(output / "worker_metadata.json", backend.metadata)
            status["weights_loaded"] = True
            adapter = adapt_checkpoint_backend(backend, config)
            bounded = BudgetedProposer(adapter, config["max_model_calls"], time.monotonic() + config["suite_timeout"])
            result = model_batch(protocol, {"model": "local/" + checkpoint.name, "temperature": 0.0,
                                 "seed": config["seed"]}, binding, output / "evaluation",
                                 variant="controlled", proposer=bounded)
            status.update(status="COMPLETED" if not result["runtime_errors"] else "COMPLETED_WITH_ERRORS", result=result)
    except Exception as exc:
        status.update(status="FAILED", error_type=type(exc).__name__)
    finally:
        status["model_calls"] = bounded.calls if bounded else 0
        receipts = output / "worker" / "inference.jsonl"
        if receipts.exists():
            records = [json.loads(line) for line in receipts.read_text(encoding="utf-8").splitlines() if line.strip()]
            status["completed_model_outputs"] = sum(r.get("response", {}).get("finish_reason") == "stop" for r in records)
        save(output / "status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/qwen_checkpoint_reeval_20261006.json")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--inference-python", default=sys.executable)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.config, args.output_dir, args.checkpoint.resolve(), args.inference_python)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "COMPLETED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
