"""Record the actual dependency-free exported-copy reproduction."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "output"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    env = read(OUTPUT / "goalbench_modular_stdlib_environment_20261006.json")
    if any(env[k] for k in ("tau2_available", "openai_available", "pydantic_available")):
        raise ValueError("Isolation proof requires no optional runtime/provider dependencies")
    tests = (OUTPUT / "goalbench_modular_stdlib_tests_20261006_final.txt").read_text(encoding="utf-8-sig")
    total = int(re.search(r"Ran (\d+) tests", tests)[1])
    skipped = int(re.search(r"OK \(skipped=(\d+)\)", tests)[1])
    raw = OUTPUT / "goalbench_modular_stdlib_run_20261006_final"
    summary = read(raw / "summary.json")
    systems = summary["domains"]["workspace"]["systems"]
    episodes = sum(s["episodes"] for s in systems.values())
    passes = sum(s["metrics"]["workspace.terminal"]["counts"].get("PASS", 0) for s in systems.values())
    replay = read(OUTPUT / "goalbench_modular_stdlib_replay_20261006_final.json")
    if passes != episodes or replay["episodes"] != episodes or any(r["status"] != "PASS" for r in replay["results"]):
        raise ValueError("Independent workspace run/replay incomplete")
    exported = OUTPUT / "goalbench_release_v0_2_candidate_final"
    for path in (ROOT / "goalbench_next").rglob("*.py"):
        if path.read_bytes() != (exported / path.relative_to(ROOT)).read_bytes():
            raise ValueError("Kernel/plugin source changed after isolation proof")
    evidence = ROOT / "evidence/modular-0.2-delivery"
    for path in raw.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".jsonl", ".md"}:
            target = evidence / "isolated-workspace" / path.relative_to(raw)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    shutil.copyfile(OUTPUT / "goalbench_modular_stdlib_replay_20261006_final.json", evidence / "isolated-replay.json")
    receipt = {"date": "2026-10-06", "environment": env, "exported_source_identical": True,
               "stdlib_tests_total": total, "passed": total - skipped, "skipped_retail_dependency_tests": skipped,
               "workspace_episodes": episodes, "terminal_passes": passes, "replay_passes": replay["episodes"],
               "new_paid_calls": 0, "package_installation": "Source distribution CLI; no third-party installation needed for workspace",
               "github_ci_run": False, "human_gold": False,
               "test_log_sha256": hashlib.sha256((OUTPUT / "goalbench_modular_stdlib_tests_20261006_final.txt").read_bytes()).hexdigest()}
    (evidence / "isolated-reproduction.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    with (ROOT / "MODULAR_REPORT.md").open("a", encoding="utf-8") as f:
        f.write(f"\n## Independent source-distribution reproduction\n\nFresh Python {env['python']} virtual environment, with no tau2, OpenAI SDK or Pydantic installed. From the exported copy: {total - skipped} modular tests passed, {skipped} Retail integration tests explicitly skipped; {episodes} workspace script episodes and {replay['episodes']} replays passed. Tested core/plugin code is identical to delivery source. No paid calls or private modules. Receipt: `evidence/modular-0.2-delivery/isolated-reproduction.json`. This verifies source-CLI independence, not a binary wheel or unimplemented external SDK integration.\n")


if __name__ == "__main__":
    main()
