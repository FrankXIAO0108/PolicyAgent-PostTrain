"""Recheck the delivered studies and the frozen 20-task Retail source without model calls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

from contracts.provenance import ROOT
from research_infra.analysis import compare
from research_infra.evaluation import evaluate
from research_infra.failures import analyze_failures
from research_infra.replay import replay_episode
from research_infra.tracker import history, read_json, save_json, sha256
from research_infra.trajectory import import_tau2


def verify(archive):
    studies = {}
    required_sources = set()
    for name in ("counter", "reward", "scalar"):
        base = archive / name
        runs = history(base / "runs")
        expected_count = {"counter": 4, "reward": 2, "scalar": 1}[name]
        if len(runs) != expected_count or any(r["status"] != "COMPLETED" for r in runs):
            raise ValueError(f"Incomplete study: {name}")
        ids = [r["manifest"]["run_id"] for r in runs]
        for run in runs:
            for source_name, expected in run["manifest"]["source"]["source_sha256"].items():
                required_sources.add((source_name, expected))
        if name != "scalar" and compare(base / "runs", ids) != read_json(base / "report/comparison.json"):
            raise ValueError("Stored comparison differs from verified run results")
        studies[name] = {r["manifest"]["run_id"]: r["result"]["result_sha256"] for r in runs}
    verify_sources(archive, required_sources)
    frozen = ROOT / "experiments/20260722_110504_retail_baseline20_trial1_deepseek"
    baseline = read_json(frozen / "baseline_summary.json")
    paths = [frozen / f"task_{t['task_id']}/returned_results.json" for t in baseline["tasks"]]
    episodes = [import_tau2(p, experiment_id="frozen-trial1") for p in paths]
    metrics = evaluate(episodes)
    if (metrics["task_success_rate"]["numerator"], metrics["task_success_rate"]["denominator"]) != (
            baseline["business_success_count"], baseline["valid_reward_count"]):
        raise ValueError("Original baseline and research view disagree")
    cases = analyze_failures(episodes)
    index = next(i for i, ep in enumerate(episodes) if ep.task_id == "59")
    statuses = Counter(r["status"] for r in replay_episode(episodes[index], source_path=paths[index]))
    return {"studies": studies, "baseline_path": frozen.relative_to(ROOT).as_posix(),
            "baseline_summary_sha256": sha256(frozen / "baseline_summary.json"),
            "sources": {p.relative_to(frozen).as_posix(): ep.source_sha256 for p, ep in zip(paths, episodes, strict=True)},
            "historical_metrics": metrics, "historical_failure_candidates": len(cases),
            "historical_candidates_with_step_id": sum(r["step_id"] is not None for r in cases),
            "task59_replay_status_counts": dict(statuses)}


def verify_sources(archive, required):
    """Locate exact run-time bytes without rewriting an earlier immutable archive."""
    snapshots = {"research_infra/replay.py": "replay_at_run.py.txt",
                 "research_infra/analysis.py": "analysis_at_run.py.txt"}
    pending = set()
    for name, expected in required:
        options = [ROOT / name]
        if name in snapshots:
            options.append(archive / snapshots[name])
        if not any(p.is_file() and sha256(p) == expected for p in options):
            pending.add((name, expected))
    for file in sorted(archive.parent.glob("*/source_snapshot.tar.gz")):
        if not pending:
            break
        names = {name for name, _ in pending}
        with tarfile.open(file) as tar:
            for member in tar:
                if member.isfile() and member.name in names:
                    with tar.extractfile(member) as stream:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
                    pending.discard((member.name, actual))
    if pending:
        raise ValueError(f"Run-time source unavailable: {sorted(pending)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "experiments/20261130_research_infra_v1")
    parser.add_argument("--output", type=Path, help="optional new JSON file")
    args = parser.parse_args()
    result = verify(args.archive)
    if args.output:
        save_json(args.output, result)
    print(json.dumps({"studies": {k: len(v) for k, v in result["studies"].items()},
                      "task_success_rate": result["historical_metrics"]["task_success_rate"],
                      "task59_replay_status_counts": result["task59_replay_status_counts"]}, indent=2))


if __name__ == "__main__":
    main()
