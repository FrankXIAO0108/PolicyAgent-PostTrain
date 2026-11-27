"""Independent 0.2 CLI; the 0.1 entry point remains untouched."""
import argparse
from pathlib import Path

from goalbench.io import read, save, file_sha
from goalbench_next.registry import load


def main():
    parser = argparse.ArgumentParser(description="GoalBench modular domain/agent runtime")
    parser.add_argument("--registry", help="Explicit trusted module:registry_factory")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--tasks", default="modular_data/tasks.v2.json")
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--tasks", default="modular_data/tasks.v2.json")
    frozen.add_argument("--domains", nargs="*")
    frozen.add_argument("--ids", nargs="*")
    frozen.add_argument("--agents", nargs="+", default=["retail-rule", "retail-controller", "workspace-rule"])
    frozen.add_argument("--repeats", type=int, default=2)
    frozen.add_argument("--review-receipts")
    frozen.add_argument("--output", required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--plan", required=True)
    execute.add_argument("--output", required=True)
    review = sub.add_parser("review-packet")
    review.add_argument("--tasks", default="modular_data/tasks.v2.json")
    review.add_argument("--output", required=True)
    for name in ("score", "verify-replay"):
        command = sub.add_parser(name)
        command.add_argument("--run", required=True)
        command.add_argument("--output", required=True)
    args = parser.parse_args()
    registry = load(args.registry)
    if args.command == "validate":
        from goalbench_next.schema import validate_suite
        print(validate_suite(read(args.tasks), registry))
    elif args.command == "freeze":
        from goalbench_next.kernel import freeze
        tasks = read(args.tasks)
        ids = args.ids
        if args.domains:
            if set(args.domains) - {t["domain"] for t in tasks}:
                raise ValueError("Unknown selected domain")
            ids = [t["id"] for t in tasks if t["domain"] in args.domains and t["split"] == "dev" and (not ids or t["id"] in ids)]
            if not ids:
                raise ValueError("Empty domain selection")
        save(args.output, freeze(tasks, args.agents, args.repeats, registry, ids,
                                 read(args.review_receipts) if args.review_receipts else None))
    elif args.command == "run":
        from goalbench_next.kernel import run
        run(read(args.plan), args.output, registry)
    elif args.command == "review-packet":
        from goalbench.io import sha
        from goalbench_next.schema import validate_suite
        tasks = read(args.tasks)
        validate_suite(tasks, registry)
        save(args.output, [{"task_id": t["id"], "domain": t["domain"], "task_sha256": sha(t), "task": t,
                            "reviewer": None, "timestamp": None, "decision": None, "notes": None,
                            "questions": ["Executable and feasible?", "Legal alternative paths allowed?", "Goal and authorization timing unambiguous?",
                                          "Domain policy correct?", "Hidden evidence excluded?", "Development exposure recorded?"]} for t in tasks])
    else:
        from goalbench_next.kernel import score, summarize
        from goalbench_next.verification import checksums, replay
        root = Path(args.run)
        checksums(root)
        plan = read(root / "plan.json")["plan"]
        results = []
        for path in sorted(root.glob("*/episode.json")):
            raw = read(path)
            task = next(t for t in plan["tasks"] if t["id"] == raw["task_id"])
            result = score(task, raw, registry) if args.command == "score" else replay(task, raw, registry)
            results.append({"episode": path.relative_to(root).as_posix(), **result})
        if len(results) != len(plan["runs"]):
            raise ValueError("Missing planned attempts; cannot silently reduce denominator")
        if args.command == "score":
            save(args.output, {"results": results, "summary": summarize(results),
                               "evaluator_sources": {str(p.relative_to(Path(__file__).parents[1])).replace("\\", "/"): file_sha(p) for p in Path(__file__).parents[1].joinpath("goalbench_next").rglob("*.py")}})
        else:
            save(args.output, {"episodes": len(results), "results": results})


if __name__ == "__main__":
    main()
