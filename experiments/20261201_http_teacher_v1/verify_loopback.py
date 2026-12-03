"""Rerun the real local HTTP/CPU teacher parity check. Default mode only reads the archive."""
import argparse
import json
from pathlib import Path
import runpy
import sys


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    sys.path.insert(0, str(root))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", type=Path, help="write measured evidence to a new path")
    args = parser.parse_args()
    results = runpy.run_path(str(root / "tests/test_http_teacher.py"))["loopback_gpt2_receipt"]()
    if args.write_report:
        with args.write_report.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(results, stream, allow_nan=False, indent=2)
            stream.write("\n")
    elif results != json.loads((here / "transport_check.json").read_bytes()):
        raise ValueError("Current teacher HTTP evidence differs from the archived check")
    print("Verified", len(results["http_receipts"]), "loopback scores and one OPD update per transport.")


if __name__ == "__main__":
    main()
