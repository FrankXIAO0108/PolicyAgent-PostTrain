import argparse
from pathlib import Path

from goalbench.io import read, save, file_sha


def main():
    parser = argparse.ArgumentParser(description="GoalBench pinned Retail extension")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--tasks", default="data/tasks.v1.json")
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--tasks", default="data/tasks.v1.json")
    freeze.add_argument("--ids", nargs="*")
    freeze.add_argument("--systems", nargs="+", default=["baseline", "controlled"])
    freeze.add_argument("--repeats", type=int, default=2)
    freeze.add_argument("--config")
    freeze.add_argument("--review-receipts")
    freeze.add_argument("--output", required=True)
    run = sub.add_parser("run")
    run.add_argument("--plan", required=True)
    run.add_argument("--mode", choices=["scripted", "api"], default="scripted")
    run.add_argument("--output", required=True)
    scoring = sub.add_parser("score")
    scoring.add_argument("--run", required=True)
    scoring.add_argument("--output", required=True)
    review = sub.add_parser("review-packet")
    review.add_argument("--tasks", default="data/tasks.v1.json")
    review.add_argument("--output", required=True)
    replay = sub.add_parser("verify-replay")
    replay.add_argument("--run", required=True)
    replay.add_argument("--output", required=True)
    comparison = sub.add_parser("compare-models")
    comparison.add_argument("--runs", nargs="+", required=True)
    comparison.add_argument("--output", required=True)
    comparison.add_argument("--system")
    comparison.add_argument("--ids", nargs="*")
    args = parser.parse_args()
    if args.command == "validate":
        from goalbench.schema import validate_suite
        print(validate_suite(read(args.tasks)))
    elif args.command == "freeze":
        from goalbench.runner import freeze as make_plan
        save(args.output, make_plan(read(args.tasks), args.ids, args.systems, args.repeats,
                                    read(args.config) if args.config else None,
                                    read(args.review_receipts) if args.review_receipts else None))
    elif args.command == "run":
        from goalbench.runner import run as execute
        execute(read(args.plan), args.output, args.mode)
    elif args.command == "score":
        from goalbench.scoring import score
        from goalbench.reporting import summarize
        run_root = Path(args.run)
        checksums = read(run_root / "checksums.json")
        if any(file_sha(run_root / name) != digest for name, digest in checksums.items()):
            raise ValueError("Raw evidence changed")
        plan = read(run_root / "plan.json")["plan"]
        scores = []
        for raw in sorted(run_root.glob("*/episode.json")):
            episode = read(raw)
            task = next(t for t in plan["tasks"] if t["id"] == episode["task_id"])
            scores.append(score(task, episode))
        sources = {name: file_sha(Path(__file__).parent / name) for name in ("scoring.py", "dialogue.py", "reporting.py", "io.py")}
        save(args.output, {"evaluator_source_sha256": sources, "raw_plan_sha256": read(run_root / "plan.json")["sha256"], "scores": scores, "summary": summarize(scores)})
    elif args.command == "review-packet":
        from goalbench.io import sha
        save(args.output, [{"task_id": t["id"], "task_sha256": sha(t), "task": t,
                            "reviewer": None, "timestamp": None, "decision": None,
                            "questions": ["Executable/solvable?", "Latest goal and consent unambiguous?",
                                          "All legitimate alternatives allowed?", "No hidden solution leaked?",
                                          "Split/source/entity exposure correct?"], "notes": None} for t in read(args.tasks)])
    elif args.command == "verify-replay":
        from goalbench.verification import verify_replay
        root = Path(args.run)
        for name, digest in read(root / "checksums.json").items():
            if file_sha(root / name) != digest:
                raise ValueError("Evidence changed")
        plan = read(root / "plan.json")["plan"]
        results = []
        for path in sorted(root.glob("*/episode.json")):
            raw = read(path)
            task = next(t for t in plan["tasks"] if t["id"] == raw["task_id"])
            results.append({"episode": path.relative_to(root).as_posix(), **verify_replay(task, raw)})
        save(args.output, {"episodes": len(results), "results": results})
    elif args.command == "compare-models":
        from goalbench.comparison import compare
        save(args.output, compare(args.runs, args.system, args.ids))


if __name__ == "__main__":
    main()
