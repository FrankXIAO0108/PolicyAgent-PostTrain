"""Explicit opt-in API evaluation with offline, source-bound run plans."""
import argparse
import hashlib
from importlib.util import find_spec
import json
import os
import sys
from pathlib import Path

from contracts.provenance import PIN, ROOT, digest, git, save
from contracts.api_budget import _budget as _budget, _number as _number, mark_interrupted_billing


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(config):
    """Bind working files without importing tau2, dotenv, or model transports."""
    spec = find_spec("tau2")
    if spec is None or not spec.origin:
        raise ValueError("The pinned tau2 installation is unavailable")
    package = Path(spec.origin).resolve().parent
    upstream = package.parents[1]
    commit = git(upstream, "rev-parse", "HEAD")
    if commit != PIN:
        raise ValueError("Upstream commit mismatch")
    # Read only the public data-directory setting, never the credential setting or .env files.
    data_dir = Path(os.environ.get("TAU2_DATA_DIR") or upstream / "data").resolve()
    policy = data_dir / "tau2/domains/retail/policy.md"
    paths = sorted(path for name in ("src", "agent", "evaluation", "posttrain", "contracts")
                   for path in (ROOT / name).rglob("*.py"))
    # Upstream agent/runtime edits matter even when its Git HEAD is unchanged.
    paths += sorted(package.rglob("*.py"))
    paths.append(policy)
    return {"project_commit": git(ROOT, "rev-parse", "HEAD"), "upstream_commit": commit,
            "working_tree_status": git(ROOT, "status", "--short"), "source_scope": "offline_api_runtime",
            "config": config, "config_sha256": digest(config), "policy_path": str(policy),
            "sources_sha256": {str(path): _file_hash(path) for path in paths}}


def _prepare(config_path, variants, tasks, config, budget):
    protocol_path = ROOT / config["protocol"]
    protocol = _read(protocol_path)
    if len(variants) != len(set(variants)):
        raise ValueError("Duplicate variant")
    ids = [episode["task_id"] for episode in protocol["episodes"]]
    if (protocol["scope"] != "PROJECT_EXTENSION_DEVELOPMENT" or not ids
            or len(ids) != len(set(ids)) or any(not task.startswith("extension:") for task in ids)):
        raise ValueError("Unique extension development tasks are required")
    if tasks:
        if len(tasks) != len(set(tasks)) or not set(tasks) <= set(ids):
            raise ValueError("Duplicate or unknown development task")
        protocol["episodes"] = [episode for episode in protocol["episodes"] if episode["task_id"] in tasks]
    manifest = provenance({"model_config": config, "protocol": protocol})
    runs = [{"task_id": episode["task_id"], "variant": variant, "max_steps": protocol["max_steps"]}
            for variant in variants for episode in protocol["episodes"]]
    plan = {"schema_version": "aftersales-api-plan-v1", "model": config["model"],
            "episodes": len(runs), "variants": variants, "runs": runs,
            "paired": set(variants) == {"baseline", "controlled"},
            "max_calls": config["max_calls"], "max_output_tokens_per_call": config["max_tokens"],
            "budget_usd": config["budget_usd"], "budget": budget,
            "request_limit_this_run": budget["remaining_calls"],
            "credential_present": None, "credential_checked": False,
            "binding": {"config_path": str(config_path.resolve()), "config_file_sha256": _file_hash(config_path),
                        "protocol_path": str(protocol_path.resolve()), "protocol_file_sha256": _file_hash(protocol_path),
                        **{key: manifest[key] for key in ("project_commit", "upstream_commit", "policy_path", "config_sha256", "sources_sha256")}}}
    plan["plan_sha256"] = digest(plan)
    return config, protocol, manifest, plan


def _verify_plan(path, current):
    frozen = _read(path)
    claimed = frozen.pop("plan_sha256")
    # Execution is a receipt field, not a change in the frozen experiment configuration.
    frozen.pop("executed", None)
    if claimed != digest(frozen) or claimed != current["plan_sha256"]:
        raise ValueError("Prepared plan changed or configuration, protocol, source, or budget drifted")


def _make_backend(config, policy_path):
    from tau2.domains.retail.utils import RETAIL_POLICY_PATH
    if Path(RETAIL_POLICY_PATH).resolve() != Path(policy_path).resolve():
        raise ValueError("Runtime policy location differs from the offline plan")
    from agent.api_backend import DeepSeekProposer
    return DeepSeekProposer(config)


def _run_batch(*args, **kwargs):
    from evaluation.regression import model_batch
    return model_batch(*args, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/aftersales_deepseek_smoke_v1.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Make billed requests only after user authorization")
    parser.add_argument("--budget-ledger", type=Path, help="Prior summary whose cumulative spend/calls count against this authorization")
    parser.add_argument("--variants", nargs="+", choices=["baseline", "controlled"], default=["baseline", "controlled"])
    parser.add_argument("--task", action="append", help="Subset of the already configured development task IDs")
    parser.add_argument("--prepared-plan", type=Path, help="Verify this offline plan before execution; configuration freezing only")
    args = parser.parse_args(argv)
    # Never overwrite earlier runs, including a preparation directory.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    backend = None
    result = {"status": "PREPARING", "executed": False, "results": [],
              "calls": None, "conservative_cost_usd": None, "billing_unknown": True}
    stage = "prepare"
    try:
        # Validate history before any model/client imports or credential access.
        config = _read(args.config)
        budget = _budget(config, args.budget_ledger)
        result.update({key: budget[key] for key in ("calls", "conservative_cost_usd", "billing_unknown")})
        config, protocol, manifest, plan = _prepare(args.config, args.variants, args.task, config, budget)
        manifest["command_argv"] = sys.argv if argv is None else ["evaluation.api_smoke", *argv]
        save(args.output_dir / "manifest.json", manifest)
        save(args.output_dir / "plan.json", plan | {"executed": False})
        if args.budget_ledger:
            save(args.output_dir / "previous_budget.json", {"source": budget["ledger"],
                 "sha256": budget["ledger_sha256"], **{key: budget[key] for key in ("calls", "conservative_cost_usd")}})
        stage = "verify_plan"
        if args.prepared_plan:
            _verify_plan(args.prepared_plan, plan)
        result["plan_sha256"] = plan["plan_sha256"]
        if not args.execute:
            result["status"] = "PREPARED"
            print(json.dumps(plan | {"executed": False}, indent=2))
            return 0
        stage = "initialize_backend"
        if not budget["remaining_calls"] or not budget["remaining_budget_usd"]:
            raise ValueError("No remaining API budget")
        backend = _make_backend(config, plan["binding"]["policy_path"])
        backend.calls, backend.estimated_cost = budget["calls"], budget["conservative_cost_usd"]
        result["executed"] = True
        stage = "execute"
        for variant in args.variants:
            result["results"].append(_run_batch(
                protocol, {"model": config["model"], "temperature": config["temperature"]},
                {"kind": "PROVIDER_MODEL_ALIAS", "weights_hash": None}, args.output_dir / variant,
                variant=variant, proposer=backend))
        result["status"] = "COMPLETED"
        failed = backend.unknown_billing or any(row["runtime_errors"] for row in result["results"])
        if failed:
            result["status"] = "FAILED"
        return 2 if failed else 0
    except (Exception, KeyboardInterrupt) as exc:
        # Preserve billing and progress, but never serialize provider exception text.
        if isinstance(exc, KeyboardInterrupt) and backend is not None:
            mark_interrupted_billing(backend, budget["calls"])
        result.update(status="FAILED", error_type=type(exc).__name__, error_stage=stage)
        return 2
    finally:
        if backend is not None:
            result.update(calls=backend.calls, conservative_cost_usd=backend.estimated_cost,
                          billing_unknown=backend.unknown_billing)
        save(args.output_dir / "summary.json", result)
        if args.execute or result["status"] == "FAILED":
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
