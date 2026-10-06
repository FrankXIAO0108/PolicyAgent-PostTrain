"""Re-execute exported simulation commands/events in a fresh isolated merchant DB."""
import argparse
import json
from pathlib import Path

from agent.cases.backend import SimulatedMerchant
from contracts.provenance import digest, save


def replay(evidence, output):
    output.mkdir(parents=True, exist_ok=False)
    operation = evidence["merchant_operation"]
    if not operation:
        result = {"verdict": "REVIEW", "reason": "No committed merchant operation to replay", "new_model_calls": 0}
    else:
        backend = SimulatedMerchant(output / "merchant.sqlite3")
        backend.seed(evidence["case"]["facts"]["order"])
        actual = backend.execute(operation["command_id"], operation["plan"])
        for event in operation["events"]:
            actual = backend.event(operation["command_id"], event["event_id"], event["kind"], event["sequence"], event["payload"])
        result = {"verdict": "PASS" if actual == operation else "FAIL", "actual_operation": actual,
                  "source_evidence_sha256": digest(evidence), "new_model_calls": 0,
                  "scope": "SIMULATED_MERCHANT_REPLAY_NOT_MODEL_REGENERATION"}
    save(output / "replay.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = replay(json.loads(args.evidence.read_text(encoding="utf-8")), args.output_dir)
    print(result["verdict"])


if __name__ == "__main__":
    main()
