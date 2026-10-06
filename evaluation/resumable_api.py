"""Task-level API batch recovery with immutable attempts and a durable request ledger."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from contracts.api_budget import _budget
from contracts.provenance import ROOT, digest, save
from evaluation.api_smoke import _prepare, _read, _verify_plan


SCOPE = "RESUMABLE_EXTENSION_DEVELOPMENT_BATCH"


def _make_backend(config, policy_path, ledger):
    from tau2.domains.retail.utils import RETAIL_POLICY_PATH
    if Path(RETAIL_POLICY_PATH).resolve() != Path(policy_path).resolve():
        raise ValueError("Runtime policy differs from the frozen plan")
    from agent.api_backend import DeepSeekProposer
    return DeepSeekProposer(config, request_ledger=ledger)


def _run_task(protocol, config, task, output, backend):
    from evaluation.regression import model_batch
    episode = next(e for e in protocol["episodes"] if e["task_id"] == task["task_id"])
    return model_batch(protocol | {"episodes": [episode]},
                       {"model": config["model"], "temperature": config["temperature"]},
                       {"kind": "PROVIDER_MODEL_ALIAS", "weights_hash": None}, output,
                       variant=task["variant"], proposer=backend)


def _binding(config, protocol, plan, run_id):
    project_roots = [ROOT / package for package in ("src", "agent", "evaluation", "posttrain", "contracts")]
    sources = plan["binding"]["sources_sha256"]
    # model_batch's frozen provenance covers project sources, Retail sources and
    # policy; the outer offline plan additionally binds all upstream Python code.
    attempt_sources = {path: sha for path, sha in sources.items()
                       if any(Path(path).is_relative_to(root) for root in project_roots)
                       or Path(path).parent.parts[-4:] == ("src", "tau2", "domains", "retail")
                       or path == plan["binding"]["policy_path"]}
    return {"run_id": run_id, "plan_sha256": plan["plan_sha256"],
            **plan["binding"], "model_config": config, "protocol": protocol,
            "attempt_model_config": {"model": config["model"], "temperature": config["temperature"]},
            "attempt_sources_sha256": attempt_sources,
            "variants": plan["variants"], "base_budget": plan["budget"]}


def _atomic_latest(path, value):
    """Only the derived latest view is replaced; receipts and attempts stay immutable."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _summary(batch, budget, output, *, started_tasks=0, error=None, invocation_id=None, budget_paused=False):
    if digest(batch["binding"]) != budget["binding_sha256"]:
        raise ValueError("Batch and request ledger identity differ")
    tasks = batch["tasks"]
    completed = [task for task in tasks if task["status"] == "COMPLETED"]
    budget_paused = budget_paused or any(task["status"] == "INTERRUPTED" and task["attempts"]
        and task["attempts"][-1].get("reason") == "BUDGET_PAUSED" for task in tasks)
    rows = [task["result"] for task in completed]
    errors = sum("ERROR" in row["termination"].get("stop_reason", "") for row in rows)
    if budget["billing_unknown"]:
        status = "BILLING_UNKNOWN"
    elif error:
        status = "INTERRUPTED" if error == "KeyboardInterrupt" else "FAILED"
    elif len(completed) == len(tasks):
        status = "COMPLETED_WITH_ERRORS" if errors else "COMPLETED"
    elif budget_paused or budget["remaining_calls"] <= 0 or budget["remaining_budget_usd"] <= 0:
        status = "PAUSED_BUDGET"
    elif any(task["status"] == "RUNNING" for task in tasks):
        status = "RUNNING_OR_INTERRUPTED"
    else:
        status = "PAUSED"
    return {"schema_version": "resumable-api-summary-v1", "scope": SCOPE, "status": status,
            "invocation_id": invocation_id, "started_tasks_this_invocation": started_tasks,
            "completed_tasks": len(completed), "total_tasks": len(tasks),
            "terminal_successes": sum(row["terminal_success"] for row in rows),
            "strict_passes": sum(row["strict_pass"] for row in rows), "runtime_errors": errors,
            "error_type": error, "batch": batch, **budget,
            "durable_ledger": {"path": str((output / "requests.sqlite3").resolve()),
                               "binding_sha256": budget["binding_sha256"]},
            "interpretation": "Completed tasks are reused; interrupted attempts are retained and may restart in fresh synthetic environments. Not within-session recovery or an independent benchmark."}


def status(output):
    from contracts.request_ledger import RequestLedger
    from evaluation.resumable_store import BatchStore
    output = Path(output).resolve()
    batch = BatchStore.read_snapshot(output)
    budget = RequestLedger.read_snapshot(output / "requests.sqlite3")
    return _summary(batch, budget, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true", help="Read committed progress without a model/client")
    parser.add_argument("--budget-ledger", type=Path)
    parser.add_argument("--variants", nargs="+", choices=["baseline", "controlled"])
    parser.add_argument("--task", action="append")
    parser.add_argument("--prepared-plan", type=Path)
    parser.add_argument("--max-new-tasks", type=int, help="Pause after this many new task attempts")
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if args.status:
        if args.execute or args.resume:
            parser.error("--status is read-only")
        report = status(output)
        print(json.dumps({k: v for k, v in report.items() if k != "batch"}, indent=2))
        return 0
    if args.resume and (not args.execute or args.budget_ledger or args.prepared_plan):
        parser.error("--resume requires --execute and inherits its original plan and budget")
    if args.max_new_tasks is not None and args.max_new_tasks < 1:
        parser.error("--max-new-tasks must be positive")
    if args.resume:
        frozen = _read(output / "plan.json")
        stored = _read(output / "run.json")
        config_path = args.config or Path(frozen["binding"]["config_path"])
        config = _read(config_path)
        variants = args.variants or frozen["variants"]
        task_ids = args.task or list(dict.fromkeys(row["task_id"] for row in frozen["runs"]))
        base_budget = frozen["budget"]
        config, protocol, manifest, plan = _prepare(config_path, variants, task_ids, config, base_budget)
        _verify_plan(output / "plan.json", plan)
        binding = _binding(config, protocol, plan, stored["binding"]["run_id"])
        if binding != stored["binding"] or stored["binding_sha256"] != digest(binding):
            raise ValueError("Run identity or frozen source binding changed")
    else:
        if output.exists():
            raise FileExistsError("New run requires a new output directory; use --resume for an execution")
        config_path = args.config or ROOT / "configs/aftersales_reliability_20261004.json"
        config = _read(config_path)
        base_budget = _budget(config, args.budget_ledger)
        config, protocol, manifest, plan = _prepare(config_path, args.variants or ["controlled"], args.task,
                                                   config, base_budget)
        if args.prepared_plan:
            _verify_plan(args.prepared_plan, plan)
        binding = _binding(config, protocol, plan, uuid4().hex)
        output.mkdir(parents=True, exist_ok=False)
        save(output / "plan.json", plan)
        save(output / "manifest.json", manifest | {"command_argv": sys.argv if argv is None else argv,
                                                    "scope": SCOPE})
        if not args.execute:
            save(output / "preparation.json", {"status": "PREPARED", "executed": False,
                                               "plan_sha256": plan["plan_sha256"], "budget": base_budget})
            print(json.dumps({"status": "PREPARED", "episodes": plan["episodes"], "output_dir": str(output)}))
            return 0
        save(output / "run.json", {"schema_version": "resumable-api-run-v1", "binding": binding,
                                    "binding_sha256": digest(binding)})
    from contracts.request_ledger import RequestLedger
    from evaluation.resumable_store import BatchStore
    tasks = [{"variant": row["variant"], "task_id": row["task_id"]} for row in plan["runs"]]
    invocation_id, started_tasks, error = uuid4().hex, 0, None
    budget_paused, active_task = False, None
    with BatchStore(output, binding, tasks, resume=args.resume) as store:
        with RequestLedger(output / "requests.sqlite3", binding=binding, initial_budget=base_budget,
                           max_calls=config["max_calls"], budget_usd=config["budget_usd"], create=not args.resume) as ledger:
            try:
                pending = store.pending_tasks()
                budget = ledger.snapshot()
                if budget["billing_unknown"]:
                    raise RuntimeError("Unsettled request requires reconciliation before further model calls")
                can_start = budget["remaining_calls"] > 0 and budget["remaining_budget_usd"] > 0
                if any(task["status"] != "COMPLETED" and task["attempts"] and
                       task["attempts"][-1].get("reason") == "BUDGET_PAUSED" for task in store.snapshot()["tasks"]):
                    can_start = False
                budget_paused = bool(pending) and not can_start
                backend = _make_backend(config, plan["binding"]["policy_path"], ledger) if pending and can_start else None
                for task in pending:
                    if budget_paused:
                        break
                    if args.max_new_tasks is not None and started_tasks >= args.max_new_tasks:
                        break
                    current = ledger.snapshot()
                    if current["billing_unknown"]:
                        break
                    if current["remaining_calls"] <= 0 or current["remaining_budget_usd"] <= 0:
                        budget_paused = True
                        break
                    attempt = store.start(task["key"])
                    active_task = task["key"]
                    backend.ledger_task_key = f"{task['key']}/{attempt.name}"
                    started_tasks += 1
                    _run_task(protocol, config, task, attempt, backend)
                    raw = _read(attempt / "0.episode.json")
                    last_call = (raw.get("model_calls") or [{}])[-1]
                    if last_call.get("error_type") in {"APIBudgetExceeded", "LedgerBudgetExceeded"}:
                        budget_paused = True
                        store.interrupt(active_task, "BUDGET_PAUSED")
                        active_task = None
                        break
                    store.complete(task["key"], attempt)
                    active_task = None
            except (Exception, KeyboardInterrupt) as exc:
                error = type(exc).__name__  # Never persist exception bodies or SDK credentials.
                if active_task is not None:
                    store.interrupt(active_task, "INVOCATION_INTERRUPTED")
            report = _summary(store.snapshot(), ledger.snapshot(), output, started_tasks=started_tasks,
                              error=error, invocation_id=invocation_id, budget_paused=budget_paused)
            history = output / "invocations"
            history.mkdir(exist_ok=True)
            receipt = history / f"{invocation_id}.json"
            save(receipt, report)
            _atomic_latest(output / "latest.json", report | {"mutable_snapshot": True,
                           "immutable_invocation": str(receipt),
                           "immutable_invocation_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()})
    print(json.dumps({k: report[k] for k in ("status", "completed_tasks", "total_tasks", "started_tasks_this_invocation",
                                            "calls", "conservative_cost_usd", "billing_unknown", "error_type")}, indent=2))
    return 0 if report["status"] in {"COMPLETED", "PAUSED", "PAUSED_BUDGET"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
