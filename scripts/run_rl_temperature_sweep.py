"""Execute only a frozen no-update sweep, stopping at any failed group."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    spec_path = Path(manifest["spec_path"])
    assert hashlib.sha256(spec_path.read_bytes()).hexdigest() == manifest["spec_sha256"]
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    for row in manifest["schedule"]:
        assert (
            hashlib.sha256(Path(row["config_path"]).read_bytes()).hexdigest()
            == row["sha256"]
        )
    args.output.mkdir(exist_ok=False)
    (args.output / "schedule.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    deadline = time.monotonic() + spec["limits"]["maximum_stage_seconds"]
    for row in manifest["schedule"]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                "Frozen sweep time budget exhausted; no automatic resume"
            )
        command = [
            sys.executable,
            "-u",
            "-m",
            "src.training.run_retail_agentic_grpo",
            "--config",
            row["config_path"],
            "--sample-only",
            "--completion-budget",
            str(spec["completion_budget"]),
            "--groups-per-task",
            "1",
            "--allow-dirty",
            "--output-dir",
            str(args.output / row["run_id"]),
        ]
        started = time.time()
        status = "FAILED"
        returncode = None
        try:
            with (args.output / (row["run_id"] + ".log")).open(
                "x", encoding="utf-8"
            ) as log:
                result = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=min(remaining, spec["limits"]["maximum_per_group_seconds"]),
                )
            returncode = result.returncode
            status = "COMPLETED" if returncode == 0 else "FAILED"
        finally:
            (args.output / (row["run_id"] + ".execution.json")).write_text(
                json.dumps(
                    {
                        "command": command,
                        "started_unix": started,
                        "finished_unix": time.time(),
                        "status": status,
                        "returncode": returncode,
                        "config_sha256": row["sha256"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        if returncode != 0:
            raise RuntimeError(
                "Sampling failed; stop the sweep and inspect " + row["run_id"]
            )
    (args.output / "complete.json").write_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "runs": 12,
                "expected_trajectories": 48,
                "weight_updates": 0,
                "temperature_selected": False,
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
