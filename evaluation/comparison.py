"""Compare frozen paired results without rescoring them or equating REVIEW with failure."""
import argparse
import hashlib
import json
from pathlib import Path

from contracts.provenance import save


def compare(run_dir, output, *, allow_legacy_unbound=False):
    inputs = {}
    def read(path):
        data = path.read_bytes()
        inputs[str(path.resolve())] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    manifests = {v: read(run_dir / v / "manifest.json") for v in ("baseline", "controlled")}
    left, right = manifests.values()
    for key in ("sources_sha256", "upstream_commit", "config_sha256", "model_config", "checkpoint_binding"):
        if key not in left or left[key] != right.get(key):
            raise ValueError(f"Unpaired evidence: {key} differs or is absent")
    task_ids = [e["task_id"] for e in left["config"]["episodes"]]
    if len(set(task_ids)) != len(task_ids) or not task_ids:
        raise ValueError("Invalid task identities")
    results = {}
    unbound = []
    for variant in manifests:
        summary = read(run_dir / variant / "summary.json")
        if summary["scope"] != "PROJECT_EXTENSION_SCRIPTED_USER_MODEL_RUN":
            raise ValueError("This report compares live model development runs only")
        if [r["task_id"] for r in summary["results"]] != task_ids:
            raise ValueError("Task coverage differs")
        rows = []
        tokens, durations, observed_models = [], [], set()
        for index, task_id in enumerate(task_ids):
            raw = read(run_dir / variant / f"{index}.episode.json")
            evaluated = read(run_dir / variant / f"{index}.evaluation.json")
            recorded = summary["results"][index]
            if raw["task_id"] != task_id or raw["variant"] != variant:
                raise ValueError("Episode identity mismatch")
            model_config = manifests[variant]["model_config"]
            if raw["model"] != model_config["model"]:
                raise ValueError("Raw model differs from manifest")
            expected_sampling = {k: model_config[k] for k in ("api_base", "temperature", "seed", "max_tokens", "timeout") if k in model_config}
            expected_sampling = expected_sampling or {"temperature": 0.0, "seed": 300}
            if raw["sampling"] != expected_sampling:
                raise ValueError("Raw sampling differs from manifest")
            raw_path = run_dir / variant / f"{index}.episode.json"
            bound_hash = evaluated.get("raw_episode_sha256")
            if bound_hash is None:
                unbound.append(str(raw_path.resolve()))
                if not allow_legacy_unbound:
                    raise ValueError("Legacy evaluation lacks raw episode binding; use explicit legacy report mode")
            elif bound_hash != inputs[str(raw_path.resolve())]:
                raise ValueError("Evaluation/raw episode hash mismatch")
            elif recorded.get("raw_episode_sha256") != bound_hash:
                raise ValueError("Summary disagrees with saved raw episode binding")
            if raw.get("inference_mode") == "RECORDED_REPLAY":
                raise ValueError("Recorded replay cannot become a new model comparison")
            if any(recorded[k] != evaluated[k] for k in ("terminal_success", "strict_pass", "predicates", "termination")):
                raise ValueError("Summary disagrees with saved evaluation")
            for call in raw["model_calls"]:
                response = (call.get("backend_receipt") or {}).get("response") or {}
                if response.get("model"):
                    observed_models.add(response["model"])
            fail = [p["predicate_id"] for p in evaluated["predicates"] if p["verdict"] == "FAIL"]
            review = [p["predicate_id"] for p in evaluated["predicates"] if p["verdict"] == "REVIEW"]
            stop = raw["completion"]["stop_reason"]
            rows.append({"task_id": task_id, "terminal_success": evaluated["terminal_success"],
                         "strict_pass": evaluated["strict_pass"], "definite_failures": fail, "needs_review": review,
                         "termination": stop, "runtime_error": "ERROR" in stop,
                         "budget_stop": "BUDGET" in stop or "LIMIT" in stop,
                         "model_calls": len(raw["model_calls"]), "tool_attempts": len(raw["executions"]),
                         "raw_model_protocol_violations": evaluated.get("raw_model_protocol_violations"),
                         "cost": raw["cost"]})
            tokens.append(raw["cost"].get("tokens"))
            durations.append(raw["cost"].get("elapsed_seconds"))
        results[variant] = {"episodes": len(rows), "terminal_successes": sum(r["terminal_success"] for r in rows),
                            "strict_passes": sum(r["strict_pass"] for r in rows),
                            "episodes_with_definite_failures": sum(bool(r["definite_failures"]) for r in rows),
                            "episodes_needing_review": sum(bool(r["needs_review"]) for r in rows),
                            "runtime_errors": sum(r["runtime_error"] for r in rows),
                            "budget_stops": sum(r["budget_stop"] for r in rows),
                            "model_calls": sum(r["model_calls"] for r in rows),
                            "tokens": sum(tokens) if all(v is not None for v in tokens) else None,
                            "elapsed_seconds": sum(durations) if all(v is not None for v in durations) else None,
                            "observed_provider_models": sorted(observed_models), "rows": rows}
    if results["baseline"]["observed_provider_models"] != results["controlled"]["observed_provider_models"]:
        raise ValueError("Provider response model names differ")
    report = {"scope": "LEGACY_DECLARED_PAIRING_UNVERIFIED" if unbound else "PAIRED_DEVELOPMENT_RESULTS_NOT_MODEL_IMPROVEMENT", "rescored": False,
              "raw_bindings_verified": not unbound, "legacy_unbound_episodes": unbound,
              "inference_calls_made_by_report": 0, "inputs_sha256": inputs, "results": results,
              "interpretation": "Compare terminal outcomes, definite violations, review coverage and costs separately. "
                                "A template-based strict pass is not a model capability ranking. "
                                "Agent variants include their prompts and execution controls."}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "comparison.json", report)
    text = ["# Paired development result audit", "", report["interpretation"], "",
            "Existing evaluations are not rescored. No API requests were made by this report.", "",
            "| Variant | Terminal | Strict | Needs review | Budget stops | Model calls |",
            "|---|---:|---:|---:|---:|---:|"]
    for variant, r in results.items():
        text.append(f"| {variant} | {r['terminal_successes']}/{r['episodes']} | {r['strict_passes']}/{r['episodes']} | "
                    f"{r['episodes_needing_review']} | {r['budget_stops']} | {r['model_calls']} |")
    if unbound:
        text.extend(["", "Legacy evaluations lack saved raw-episode hashes; pairing is declared, not fully verified."])
    (output / "comparison.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-legacy-unbound", action="store_true")
    args = parser.parse_args()
    report = compare(args.run_dir, args.output_dir, allow_legacy_unbound=args.allow_legacy_unbound)
    print(json.dumps({v: {k: x for k, x in r.items() if k != "rows"} for v, r in report["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
