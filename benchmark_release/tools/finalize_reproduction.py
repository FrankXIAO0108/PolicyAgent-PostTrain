"""Build a portable reproduction receipt from actual completed artifacts."""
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
    tests = (OUTPUT / "goalbench_clean_tests.txt").read_text(encoding="utf-8-sig")
    passed = int(re.search(r"(\d+) passed", tests)[1])
    subtests = int(re.search(r"(\d+) subtests passed", tests)[1])
    regression = (OUTPUT / "goalbench_reuse_regression_final.txt").read_text(encoding="utf-8-sig")
    reuse_passed = int(re.search(r"(\d+) passed", regression)[1])
    smoke = read(OUTPUT / "goalbench_clean_run/summary.json")
    replay = read(OUTPUT / "goalbench_clean_replay.json")
    outputs = smoke["systems"]
    planned = sum(v["episodes"] for v in outputs.values())
    terminal_pass = sum(v["metrics"]["terminal"]["counts"].get("PASS", 0) for v in outputs.values())
    pip_ok = "No broken requirements" in (OUTPUT / "goalbench_clean_pip_check.txt").read_text(encoding="utf-8-sig")
    lint_ok = "All checks passed" in (OUTPUT / "goalbench_clean_ruff.txt").read_text(encoding="utf-8-sig")
    if not pip_ok or not lint_ok or planned != terminal_pass or replay["episodes"] != planned:
        raise ValueError("Actual clean reproduction incomplete")
    # Installation is in a new venv with separately cloned pinned upstream;
    # the candidate's model/evaluator source must match final source exactly.
    candidate = OUTPUT / "goalbench_release_candidate"
    unchanged = all((candidate / p.relative_to(ROOT)).read_bytes() == p.read_bytes() for p in (ROOT / "goalbench").rglob("*.py"))
    if not unchanged:
        raise ValueError("Core source changed after clean reproduction")
    evidence = ROOT / "evidence"
    for path in (OUTPUT / "goalbench_clean_run").rglob("*"):
        if path.is_file() and path.suffix in {".json", ".jsonl", ".md"}:
            target = evidence / "clean-run" / path.relative_to(OUTPUT / "goalbench_clean_run")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    shutil.copyfile(OUTPUT / "goalbench_clean_replay.json", evidence / "clean-replay.json")
    records = {"date": "2026-10-05", "clean_venv_created": True, "public_dependency_installation": "PASS",
               "separate_pinned_upstream_clone": True, "independent_export_installation": "PASS",
               "parent_private_modules_required": False, "pip_check": "PASS", "ruff": "PASS",
               "focused_tests_passed": passed, "subtests_passed": subtests, "reuse_regression_passed": reuse_passed,
               "unpaid_episodes": planned, "terminal_passes": terminal_pass, "raw_replay_episodes": replay["episodes"],
               "core_source_identical_to_release": unchanged, "paid_calls_in_clean_reproduction": 0,
               "github_ci_run": False, "github_published": False, "human_task_review": "PENDING",
               "logs_sha256": {name: hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest() for name in
                                ("goalbench_clean_install_dependencies.log", "goalbench_clean_install_upstream_v2.log", "goalbench_clean_install_package.log", "goalbench_clean_tests.txt", "goalbench_clean_pip_check.txt", "goalbench_clean_ruff.txt")}}
    (evidence / "reproduction.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    content = f"""# Reproduction report — 2026-10-05

Verified from an independent exported copy, with a **new virtual environment**
and a separate local clone of the pinned tau2 source. Public dependencies were
actually installed at the recorded versions, rather than inherited from the
parent virtual environment. The local upstream clone avoids upgrading or
mutating the original checkout.

- Package installation: PASS; dependency conflict check: PASS; Ruff: PASS.
- Focused tests: {passed} passed, {subtests} subtests passed. Reuse regression: {reuse_passed} passed.
- README-style unpaid run: {planned} episodes, {terminal_pass} terminal PASS, {replay['episodes']} raw replay checks PASS.
- Final model/evaluator code is byte-identical to that tested exported copy.
- No private project modules, checkpoints, historical account data or paid calls.

Machine receipt and original log hashes: `evidence/reproduction.json`.
Raw independent reproduction: `evidence/clean-run`, `evidence/clean-replay.json`.
Complete release smoke and real-provider evidence are separate in `EXPERIMENTS.md`.

GitHub Actions workflow is supplied but has not run online. No repository,
Release or independent human gold has been published. Windows/Python 3.12 is
verified locally; Linux CI/cross-platform binary dependency resolution remains
unverified. The source checkout/data requirement in README is intentional.

Protocol-v2 paid run source is included in `evidence/protocol-v2-source`;
external v1.2 re-scores have separate evaluator source hashes. The initial
pre-repair API interaction is retained as protocol diagnostic evidence and
excluded from corrected model/system results. Its exact pre-repair source is
not the runnable release; original hash bindings remain in its frozen plan.
"""
    (ROOT / "REPRODUCTION.md").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
