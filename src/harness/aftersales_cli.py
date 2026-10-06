"""Legacy combined CLI; prefer agent.cli, evaluation.cli and posttrain.cli."""
import argparse
import json
from pathlib import Path
from loguru import logger
from contracts.model import checkpoint_config, inspect_checkpoint
from contracts.provenance import ROOT, save
from agent.cli import chat
from evaluation.regression import freeze, model_batch, verify_seal
from src.harness.aftersales_data import export_candidate, training_preflight

def batch(config_path, output):
    from evaluation.batch import batch as implementation
    return implementation(config_path, output, candidate_exporter=export_candidate)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("batch")
    run.add_argument("--config", type=Path, default=ROOT / "configs/aftersales_extension_v1.json")
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--seal", type=Path)
    seal = sub.add_parser("freeze")
    seal.add_argument("--config", type=Path, default=ROOT / "configs/aftersales_extension_v1.json")
    seal.add_argument("--output", type=Path, required=True)
    models = sub.add_parser("model-batch")
    models.add_argument("--protocol", type=Path, default=ROOT / "configs/aftersales_model_protocol_v1.json")
    models.add_argument("--model-config", type=Path, required=True)
    models.add_argument("--variant", choices=["baseline", "controlled"], default="controlled")
    models.add_argument("--output-dir", type=Path, required=True)
    models.add_argument("--seal", type=Path, required=True)
    inspect = sub.add_parser("checkpoint-inspect")
    inspect.add_argument("--checkpoint", type=Path, required=True)
    inspect.add_argument("--output", type=Path, required=True)
    interactive = sub.add_parser("chat")
    interactive.add_argument("--model-config", type=Path, required=True)
    interactive.add_argument("--output-dir", type=Path, required=True)
    interactive.add_argument("--resume", type=Path)
    check = sub.add_parser("checkpoint-check")
    check.add_argument("--model-config", type=Path, required=True)
    train = sub.add_parser("training-preflight")
    train.add_argument("--kind", choices=["sft", "grpo"], required=True)
    train.add_argument("--config", type=Path, required=True)
    export = sub.add_parser("export-candidate")
    export.add_argument("--source", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logger.disable("tau2")
    if args.command == "batch":
        if args.seal:
            verify_seal(args.seal, args.config)
        result = batch(args.config, args.output_dir)
    elif args.command == "freeze":
        result = {"seal_sha256": freeze(args.config, args.output)}
    elif args.command == "model-batch":
        verify_seal(args.seal, args.protocol)
        config, binding = checkpoint_config(args.model_config)
        result = model_batch(json.loads(args.protocol.read_text(encoding="utf-8-sig")), config,
                             binding, args.output_dir, args.variant)
    elif args.command == "checkpoint-inspect":
        result = inspect_checkpoint(args.checkpoint)
        save(args.output, result)
    elif args.command == "chat":
        chat(args.output_dir, args.model_config, args.resume)
        return 0
    elif args.command == "checkpoint-check":
        result = checkpoint_config(args.model_config)[1]
    elif args.command == "training-preflight":
        return training_preflight(args.kind, args.config)
    else:
        result = export_candidate(json.loads(args.source.read_text(encoding="utf-8")), args.source, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
