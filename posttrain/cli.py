"""Export reviewed-data candidates or preflight the existing training engines."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-candidate")
    export.add_argument("--source", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    decisions = commands.add_parser("export-decisions")
    decisions.add_argument("--source", type=Path, required=True)
    decisions.add_argument("--output-dir", type=Path, required=True)
    check = commands.add_parser("preflight")
    check.add_argument("--kind", choices=["sft", "grpo"], required=True)
    check.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export-decisions":
        from posttrain.decisions import export_decisions
        result = export_decisions(args.source, args.output_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    from posttrain.data import export_candidate, training_preflight
    if args.command == "preflight":
        return training_preflight(args.kind, args.config)
    result = export_candidate(json.loads(args.source.read_text(encoding="utf-8-sig")), args.source, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
