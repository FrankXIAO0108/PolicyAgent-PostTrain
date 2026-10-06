"""Run or seal development evaluations independently of training."""
import argparse
import json
from pathlib import Path

from loguru import logger

from contracts.model import checkpoint_config
from contracts.provenance import ROOT
from evaluation.batch import batch
from evaluation.regression import freeze, model_batch, verify_seal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("batch")
    probe.add_argument("--config", type=Path, default=ROOT / "configs/aftersales_extension_v1.json")
    probe.add_argument("--seal", type=Path)
    probe.add_argument("--output-dir", type=Path, required=True)
    seal = commands.add_parser("freeze")
    seal.add_argument("--config", type=Path, default=ROOT / "configs/aftersales_extension_v1.json")
    seal.add_argument("--output", type=Path, required=True)
    models = commands.add_parser("model-batch")
    models.add_argument("--protocol", type=Path, default=ROOT / "configs/aftersales_model_protocol_v1.json")
    models.add_argument("--seal", type=Path, required=True)
    models.add_argument("--model-config", type=Path, required=True)
    models.add_argument("--variant", choices=["baseline", "controlled"], default="controlled")
    models.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logger.disable("tau2")
    if args.command == "batch":
        if args.seal:
            verify_seal(args.seal, args.config)
        result = batch(args.config, args.output_dir)
    elif args.command == "freeze":
        result = {"seal_sha256": freeze(args.config, args.output)}
    else:
        verify_seal(args.seal, args.protocol)
        config, binding = checkpoint_config(args.model_config)
        from agent.protocol_adapter import EndpointCheckpointProposer, adapt_checkpoint_backend
        proposer = adapt_checkpoint_backend(EndpointCheckpointProposer(), config)
        result = model_batch(json.loads(args.protocol.read_text(encoding="utf-8-sig")), config,
                             binding, args.output_dir, args.variant, proposer=proposer)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
