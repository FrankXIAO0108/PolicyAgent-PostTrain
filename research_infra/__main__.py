"""Command-line entry point for offline studies and read-only historical projections."""
import argparse
import json
import sys
from pathlib import Path

from contracts.provenance import ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo_parser = commands.add_parser("demo", help="run the complete synthetic CPU study")
    demo_parser.add_argument("--config", type=Path, default=ROOT / "configs/research_counter_v1.json")
    demo_parser.add_argument("--output", type=Path, required=True)
    credit = commands.add_parser("training-demo", help="measure native toy policy logprobs and run a CPU update")
    credit.add_argument("--output", type=Path, required=True)
    credit.add_argument("--seed", type=int, default=0)
    reward = commands.add_parser("reward-ablation", help="rescore identical trajectories under different rewards")
    reward.add_argument("jsonl", type=Path)
    reward.add_argument("--weights", type=Path, default=ROOT / "configs/research_reward_ablation_v1.json")
    reward.add_argument("--output", type=Path, required=True)
    history_parser = commands.add_parser("history")
    history_parser.add_argument("--root", type=Path, default=ROOT / "experiments")
    history_parser.add_argument("--study")
    history_parser.add_argument("--kind")
    history_parser.add_argument("--run-id")
    history_parser.add_argument("--summary", action="store_true", help="omit full configuration and metric maps")
    history_parser.add_argument("--status", choices=["STARTED", "COMPLETED", "FAILED"])
    checkpoints = commands.add_parser("checkpoints", help="list saved or source-bound research weights and capabilities")
    checkpoints.add_argument("--root", type=Path, default=ROOT / "experiments")
    checkpoints.add_argument("--run-id")
    checkpoints.add_argument("--validate-load", action="store_true", help="also reload selected weights on CPU")
    for action in ("inspect-checkpoint", "resume"):
        native = commands.add_parser(action, help="inspect research weights or validate/restore a native training checkpoint")
        native.add_argument("--checkpoint", type=Path, required=True)
        native.add_argument("--config", type=Path, help="original config for a native training checkpoint")
        if action == "resume":
            native.add_argument("--output", type=Path, required=True, help="new continuation directory")
    comparison = commands.add_parser("compare")
    comparison.add_argument("--root", type=Path, required=True)
    comparison.add_argument("--runs", nargs="+", required=True)
    comparison.add_argument("--output", type=Path, required=True)
    project = commands.add_parser("import-tau2", help="project a raw returned_results.json")
    project.add_argument("source", type=Path)
    project.add_argument("--record-index", type=int, default=0)
    project.add_argument("--experiment-id")
    project.add_argument("--output", type=Path, required=True)
    for name in ("query", "evaluate", "replay", "failures"):
        command = commands.add_parser(name)
        command.add_argument("jsonl", type=Path)
        command.add_argument("--task-id")
        command.add_argument("--episode-id")
        command.add_argument("--experiment-id")
        command.add_argument("--output", type=Path)
        if name == "replay":
            command.add_argument("--step-id", type=int)
            command.add_argument("--source", type=Path, help="original bound tau2 file for local Retail re-execution")
    paper = commands.add_parser("register-paper")
    paper.add_argument("record", type=Path)
    paper.add_argument("--root", type=Path, required=True)
    paper.add_argument("--runs-root", type=Path, required=True)
    args = parser.parse_args(argv)
    from .tracker import catalog, read_json, save_json
    command = [sys.executable, "-m", "research_infra", *(sys.argv[1:] if argv is None else argv)]
    if args.command == "demo":
        from .demo import demo
        result = demo(args.config, args.output, command=command)
    elif args.command == "training-demo":
        from .training_demo import run_training_demo
        from .tracker import Run, sha256
        toy_config = ROOT / "mini-agent-rl/configs/toy.json"
        recipe = read_json(toy_config)
        settings = {
            "model": {"kind": recipe["backend"], "initial_logit": recipe["initial_logit"]},
            "dataset": "arithmetic-environment-v1", "prompt": "lookup, add, submit",
            "reward": "arithmetic-terminal-v1", "training": {"method": "scalar-grpo", "updates": 1,
                "base_config_sha256": sha256(toy_config), "learning_rate": recipe["learning_rate"],
                "clip": recipe["clip_epsilon"], "beta": recipe["beta"]},
            "evaluation": "group-relative-objective-v1", "task_ids": ["arithmetic"],
            "environment": "mini-agent-rl/arithmetic", "tools": ["lookup", "add", "submit"],
            "sampling": {k: recipe[k] for k in ("group_size", "max_steps", "max_completion_tokens")},
        }
        spec = {"study": "Scalar GRPO update", "kind": "training_algorithm", "variant": "scalar-grpo",
                "hypothesis": "A sampled outcome reward can drive a single CPU policy update.",
                "factors": ["training.method"], "settings": settings, "seed": args.seed}
        args.output.mkdir(parents=True, exist_ok=False)
        with Run(args.output / "runs", spec, command=command) as run:
            measured = run_training_demo(run.path / "training", seed=args.seed)
            metrics = {"action_tokens": measured["action_tokens"], "observation_tokens": measured["observation_tokens"],
                       "mean_reward": sum(measured["rewards"]) / measured["candidate_count"],
                       "objective_loss": measured["research_objective"]["loss"],
                       "logit_before": measured["mini_scalar_sgd_update"]["logit_before"],
                       "logit_after": measured["mini_scalar_sgd_update"]["logit_after"]}
            files = ["training/" + name for name in [*measured["artifacts"], "summary.json"]]
            run.finish(metrics, files, cost_usd=measured["cost_usd"])
        result = {"run_id": run.run_id, "metrics": metrics, "summary": str(run.path / "training/summary.json")}
    elif args.command == "reward-ablation":
        from .studies import rescore_study
        report = rescore_study(args.jsonl, args.output, read_json(args.weights), command=command)
        result = {"runs": len(report["runs"]), "report": str(args.output / "report")}
    elif args.command == "history":
        result = []
        for path, r in catalog(args.root, study=args.study, status=args.status, kind=args.kind, run_id=args.run_id):
            config = r["manifest"]["config"]
            outcome = r["result"] or {}
            row = {"run_id": r["manifest"]["run_id"], "path": path.relative_to(args.root.resolve()).as_posix(),
                   "status": r["status"], **{k: config[k] for k in ("study", "kind", "seed", "variant")}}
            if not args.summary:
                row.update(config=config, metrics=outcome.get("metrics"), runtime_seconds=outcome.get("runtime_seconds"),
                           cost_usd=outcome.get("cost_usd"), resources=outcome.get("resources"))
            result.append(row)
    elif args.command == "checkpoints":
        from .checkpoints import checkpoint_inventory
        result = checkpoint_inventory(args.root, run_id=args.run_id, validate_load=args.validate_load)
    elif args.command in {"inspect-checkpoint", "resume"}:
        from .checkpoints import native_checkpoint
        result = native_checkpoint(args.checkpoint, args.config, output=getattr(args, "output", None))
    elif args.command == "compare":
        from .analysis import compare, export_table
        export_table(compare(args.root, args.runs), args.output)
        result = {"output": str(args.output)}
    elif args.command == "register-paper":
        from .analysis import register_paper
        result = {"record": str(register_paper(args.root, read_json(args.record), args.runs_root))}
    elif args.command == "import-tau2":
        from .trajectory import import_tau2, write_episodes
        ep = import_tau2(args.source, record_index=args.record_index, experiment_id=args.experiment_id)
        write_episodes(args.output, [ep])
        result = {"episode_id": ep.episode_id, "steps": len(ep.steps), "output": str(args.output)}
    else:
        from .trajectory import read_episodes, write_episodes
        filters = {k: getattr(args, k) for k in ("task_id", "episode_id", "experiment_id") if getattr(args, k)}
        rows = read_episodes(args.jsonl, **filters)
        if args.command == "query":
            if args.output:
                write_episodes(args.output, rows)
            result = [{"experiment_id": e.experiment_id, "episode_id": e.episode_id, "task_id": e.task_id,
                       "steps": len(e.steps), "source_sha256": e.source_sha256} for e in rows]
        elif args.command == "evaluate":
            from .evaluation import evaluate_groups
            result = evaluate_groups(rows)
        elif args.command == "failures":
            from .failures import analyze_failures, failure_counts
            cases = analyze_failures(rows)
            result = {"candidates": cases, "counts": failure_counts(cases)}
        else:
            from .replay import replay_episodes
            source = args.source or (args.jsonl if args.jsonl.suffix == ".gz" else None)
            result = replay_episodes(rows, args.step_id, source_path=source)
        if args.output and args.command != "query":
            save_json(args.output, result)
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
