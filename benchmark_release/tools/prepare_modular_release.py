"""Populate review material from real artifacts; preserve the original 0.1 bytes."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "output"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    protected = read(OUTPUT / "goalbench_modular_20261006_initial.json")
    changed = [name for name, digest in protected.items() if hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest() != digest]
    if changed:
        raise ValueError("Original 0.1 source/data/archive changed")
    source = OUTPUT / "goalbench_modular_smoke_20261006_final_delivery"
    scores = read(source / "scores.json")
    replay = read(OUTPUT / "goalbench_modular_replay_20261006_final_delivery.json")
    if replay["episodes"] != len(scores) or any(r["status"] != "PASS" for r in replay["results"]):
        raise ValueError("Replay incomplete")
    test_text = (OUTPUT / "goalbench_modular_tests_20261006_final_delivery.txt").read_text(encoding="utf-8-sig")
    passed = int(re.search(r"(\d+) passed", test_text)[1])
    subtests = int(re.search(r"(\d+) subtests passed", test_text)[1])
    if "All checks passed" not in (OUTPUT / "goalbench_modular_ruff_20261006_final_delivery.txt").read_text(encoding="utf-8-sig"):
        raise ValueError("Lint failed")
    evidence = ROOT / "evidence/modular-0.2-delivery"
    evidence.mkdir(exist_ok=False)
    for path in source.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".jsonl", ".md"}:
            target = evidence / "run" / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    shutil.copyfile(OUTPUT / "goalbench_modular_replay_20261006_final_delivery.json", evidence / "replay.json")
    shutil.copyfile(OUTPUT / "goalbench_modular_review_packet_20261006_final.json", evidence / "review-packet.json")
    receipt = {"date": "2026-10-06", "version": "0.2.0", "focused_and_legacy_tests": passed,
               "subtests": subtests, "ruff": "PASS", "scripted_episodes": len(scores), "replayed_episodes": replay["episodes"],
               "protected_0_1_files": len(protected), "changed_0_1_files": changed, "paid_api_calls": 0,
               "human_review": "PENDING", "github_published": False, "github_ci_run": False}
    (evidence / "validation.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    text = "# Modular 0.2 implementation and verification\n\nDate: 2026-10-06. Provisional engineering preview.\n\n"
    text += "Core: domain-neutral events, budgets, faults, evidence, freezing and reporting. Plugins: pinned Retail plus simulated document workspace. Adapters: public rule, AftersalesAgent bridge, ordinary function adapter and separately registered batch-read example. No kernel/validator/scorer modification is needed to add the external example.\n\n"
    text += f"Actual tests: **{passed} passed, {subtests} subtests passed**; Ruff PASS. **{len(scores)} scripted episodes**, **{replay['episodes']} independent environment replays PASS**. **{len(protected)} original 0.1 source/task/spec/archive hashes unchanged**. New paid calls: **0**.\n\n"
    text += "| Domain | Agent | Unique tasks | Samples | Terminal PASS | Terminal FAIL | ERROR |\n|---|---|---:|---:|---:|---:|---:|\n"
    for domain in sorted({r["domain"] for r in scores}):
        for agent in sorted({r["system"] for r in scores if r["domain"] == domain}):
            rows = [r for r in scores if r["domain"] == domain and r["system"] == agent]
            statuses = [r["checks"][domain + ".terminal"]["status"] for r in rows]
            text += f"| {domain} | {agent} | {len({r['task_id'] for r in rows})} | {len(rows)} | {statuses.count('PASS')} | {statuses.count('FAIL')} | {statuses.count('ERROR')} |\n"
    text += "\nCounts are engineering probes, not learned-model outcomes or independent new task samples. Retail still includes all 20 dev cases and its controller capability failures; 4 candidate tests stay inactive. Workspace adds 9 synthetic dev workflows. No population/model-improvement claim. Reports remain domain-separated with no overall reward.\n\n"
    text += "## Concrete extension proofs\n\nWorkspace accepts read batches and unconfirmed draft edits but requires fresh publishing consent. Typed evidence can accompany normal text, with no mandatory Retail-shaped JSON. Tests cover missing consent with correct state, channel changes, cancellation, conditional consent, private publication, early false claims, unknown retry, unexpected entities, failed evaluators and missing-check denominators. Hidden payload/state/future events are absent from adapter observations; executable tools are not supplied to agents.\n\n"
    text += "## Compatibility and limits\n\nThe new Retail controller is the AftersalesAgent bridge, not the full old Session with prechecks/readbacks. Different adapter identity is explicit; do not attribute old/new differences to model learning. Workspace is a simulation. Free-text semantics outside bounded checks remain REVIEW. In-process trusted registration is not OS isolation. Other SDK/framework integrations require adapters; they are not already verified. No new real-model run, human gold or GitHub publication.\n\n"
    text += "Raw evidence: `evidence/modular-0.2-delivery/run`; replay: `evidence/modular-0.2-delivery/replay.json`; reviewer decisions remain blank in `review-packet.json`. Intermediate protocol/code runs remain in local output and are not pooled with this release run.\n"
    (ROOT / "MODULAR_REPORT.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
