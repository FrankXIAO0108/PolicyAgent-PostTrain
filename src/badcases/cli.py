"""Phase-1 CLI: frozen evidence import, search and full-trajectory inspection."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from pydantic import ValidationError

from src.badcases.store import CaseStore
from src.badcases.presentation import render_case
from src.harness.evidence_adapter import adapt_source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("import")
    ingest.add_argument("--source", type=Path, required=True)
    ingest.add_argument("--format", dest="format_name", choices=["tau2", "rollout", "stateful"], required=True)
    ingest.add_argument("--manifest", type=Path)
    ingest.add_argument("--lineage", type=Path)
    ingest.add_argument("--environment-evidence", type=Path)
    ingest.add_argument("--task")
    ingest.add_argument("--include-controls", action="store_true")
    ingest.add_argument("--receipt", type=Path, help="New admission receipt; never overwrite")
    listing = commands.add_parser("list")
    listing.add_argument("--task")
    listing.add_argument("--reason")
    listing.add_argument("--model")
    listing.add_argument("--limit", type=int, default=100)
    show = commands.add_parser("show")
    show.add_argument("case_id")
    show.add_argument("--format", dest="output_format", choices=["json", "markdown"], default="json")
    show.add_argument("--output", type=Path)
    commands.add_parser("clusters")
    verify = commands.add_parser("check-sources")
    verify.add_argument("case_id")
    packet = commands.add_parser("export-review")
    packet.add_argument("case_id")
    packet.add_argument("--output-dir", type=Path, required=True)
    submission = commands.add_parser("submit-review")
    submission.add_argument("--submission", type=Path, required=True)
    submission.add_argument("--packet-dir", type=Path, required=True)
    submission.add_argument("--expected-revision", type=int, required=True)
    history = commands.add_parser("review-history")
    history.add_argument("case_id")
    lineage = commands.add_parser("verify-lineage")
    lineage.add_argument("case_id")
    lineage.add_argument("--upstream-root", type=Path, required=True)
    lineage.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command != "import" and not args.db.is_file():
            raise FileNotFoundError("Case pool does not exist")
        if args.command == "import":
            if args.receipt and args.receipt.exists():
                raise FileExistsError("Admission receipt already exists")
            # Validate all input before creating the database.
            rows = adapt_source(args.source, format_name=args.format_name, manifest_path=args.manifest,
                                lineage_path=args.lineage, evidence_path=args.environment_evidence,
                                task_id=args.task, include_controls=args.include_controls)
            imported = CaseStore(args.db).import_evidence(rows)
            result = {"adapted": len(rows), "created": sum(r["created"] for r in imported),
                      "existing": sum(not r["created"] for r in imported), "cases": imported,
                      "review_state": "PENDING", "training_status": "BLOCKED"}
            if args.receipt:
                from src import badcases
                from contracts import episode, json_io
                from evaluation import evidence_adapter

                code_files = [Path(__file__), Path(episode.__file__), Path(json_io.__file__),
                              Path(evidence_adapter.__file__),
                              Path(badcases.__file__).with_name("store.py"),
                              Path(badcases.__file__).with_name("schema.py")]
                receipt = {"schema_version": "case-admission-receipt-v1", "result": result,
                           "command_argv": list(argv) if argv is not None else sys.argv[1:],
                           "source_refs": [r.model_dump(mode="json") for row in rows for r in row.source_refs],
                           "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest().upper() for p in code_files}}
                args.receipt.parent.mkdir(parents=True, exist_ok=True)
                with args.receipt.open("x", encoding="utf-8") as stream:
                    json.dump(receipt, stream, ensure_ascii=False, indent=2)
        else:
            store = CaseStore(args.db)
            if args.command == "list":
                result = store.list_cases(task_id=args.task, reason=args.reason, model=args.model, limit=args.limit)
            elif args.command == "clusters":
                result = store.cluster_counts()
            elif args.command == "export-review":
                from src.badcases.review import export_review
                result = export_review(store, args.case_id, args.output_dir)
            elif args.command == "submit-review":
                from src.badcases.review import submit_review
                result = submit_review(store, args.submission, args.packet_dir, expected_revision=args.expected_revision)
            elif args.command == "review-history":
                result = store.review_history(args.case_id)
            elif args.command == "verify-lineage":
                if args.output.exists():
                    raise FileExistsError("Verification output already exists")
                result = store.verify_lineage(args.case_id, args.upstream_root)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x", encoding="utf-8") as stream:
                    json.dump(result, stream, ensure_ascii=False, indent=2)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0 if result["ready"] else 2
            elif args.command == "show":
                result = store.get_case(args.case_id)
                rendered = render_case(result) if args.output_format == "markdown" else json.dumps(result, ensure_ascii=False, indent=2)
                if args.output:
                    with args.output.open("x", encoding="utf-8") as stream:
                        stream.write(rendered)
                else:
                    print(rendered)
                return 0
            else:
                refs = store.get_case(args.case_id)["source_locations"]
                result = []
                for ref in refs:
                    path = Path(ref["path"])
                    actual = hashlib.sha256(path.read_bytes()).hexdigest().upper() if path.is_file() else None
                    result.append({**ref, "matches": actual == ref["sha256"].upper()})
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0 if all(r["matches"] for r in result) else 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, KeyError, OSError, ValidationError, sqlite3.Error, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "REJECTED", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
