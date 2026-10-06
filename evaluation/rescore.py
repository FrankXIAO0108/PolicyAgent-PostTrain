"""Reassess saved development trajectories with the current verifier; no Agent execution."""
import argparse
import hashlib
import json
from pathlib import Path

from contracts.provenance import digest, save
from evaluation.aftersales import evaluate
from evaluation.api_smoke import provenance as current_provenance


SOURCE_SCOPE = "PROJECT_EXTENSION_SCRIPTED_USER_MODEL_RUN"
SCOPE = "OFFLINE_VERIFIER_REASSESSMENT"


def _development_metadata(value):
    """Check metadata containers only; message text and tool arguments are not provenance."""
    if not isinstance(value, dict):
        raise ValueError("Source metadata must be an object")
    marker = value.get("final_holdout")
    if marker is not None and (type(marker) is not bool or marker):
        raise ValueError("Final holdout or invalid holdout metadata cannot be reassessed")
    if "usage_role" in value and value["usage_role"] != "DEVELOPMENT":
        raise ValueError("Conflicting non-development source metadata")
    if "source_split" in value and value["source_split"] not in {"UNKNOWN", "TRAIN", "DEV"}:
        raise ValueError("Unsupported development source split")
    for key in ("info", "source_data"):
        if value.get(key) is not None:
            _development_metadata(value[key])


def _load_source(run_dir):
    inputs = {}

    def read(name):
        path = run_dir / name
        data = path.read_bytes()
        inputs[str(path.resolve())] = hashlib.sha256(data).hexdigest()
        return json.loads(data.decode("utf-8-sig"))

    manifest, summary, lineage = read("manifest.json"), read("summary.json"), read("lineage.json")
    protocol = manifest["config"]
    for value in (manifest, summary, lineage, protocol):
        _development_metadata(value)
    if (protocol["scope"] != "PROJECT_EXTENSION_DEVELOPMENT" or summary["scope"] != SOURCE_SCOPE
            or manifest["config_sha256"] != digest(protocol)):
        raise ValueError("Source must have a bound development protocol and original model-run scope")
    episodes = protocol["episodes"]
    ids = [row["task_id"] for row in episodes]
    if not ids or len(set(ids)) != len(ids) or any(not item.startswith("extension:") for item in ids):
        raise ValueError("Invalid source task identities")
    if lineage.get("task_ids") != ids or lineage.get("usage_role") != "DEVELOPMENT":
        raise ValueError("Source lineage task identities or usage role differ")
    variant, model_config = manifest["variant"], manifest["model_config"]
    model = model_config["model"]
    if (variant not in {"baseline", "controlled"} or manifest["task_ids"] != ids
            or summary["variant"] != variant or summary["model"] != model or summary["episodes"] != len(ids)
            or [row["task_id"] for row in summary["results"]] != ids):
        raise ValueError("Source manifest and summary identities differ")
    for suffix in ("episode", "evaluation"):
        if {path.name for path in run_dir.glob(f"*.{suffix}.json")} != {f"{i}.{suffix}.json" for i in range(len(ids))}:
            raise ValueError("Source episode/evaluation coverage differs from the protocol")
    sampling = {key: model_config[key] for key in ("api_base", "temperature", "seed", "max_tokens", "timeout") if key in model_config}
    sampling = sampling or {"temperature": 0.0, "seed": 300}
    rows = []
    for index, task_id in enumerate(ids):
        raw = read(f"{index}.episode.json")
        old = read(f"{index}.evaluation.json")
        recorded = summary["results"][index]
        raw_path = run_dir / f"{index}.episode.json"
        raw_hash = inputs[str(raw_path.resolve())]
        _development_metadata(raw)
        if raw.get("source_split") != lineage.get("source_split"):
            raise ValueError("Raw episode and source lineage splits differ")
        if (raw.get("inference_mode") == "RECORDED_REPLAY" or raw.get("usage_role") != "DEVELOPMENT"
                or raw.get("final_holdout") or raw.get("source_split") not in {"UNKNOWN", "TRAIN", "DEV"}
                or raw.get("schema_version") != "aftersales-episode-v1"):
            raise ValueError("Only original development episodes can be reassessed")
        if (raw["task_id"] != task_id or raw["variant"] != variant or raw["model"] != model
                or raw["sampling"] != sampling
                or raw["guard_mode"] != ("ENFORCE" if variant == "controlled" else "OFF")):
            raise ValueError("Episode identity or sampling differs from source manifest")
        if old.get("raw_episode_sha256") != raw_hash or recorded.get("raw_episode_sha256") != raw_hash:
            raise ValueError("Source raw/evaluation/summary hash binding mismatch")
        if old["scope"] != "PROJECT_EXTENSION_DEVELOPMENT" or any(k not in recorded or recorded[k] != v for k, v in old.items()):
            raise ValueError("Source summary disagrees with saved evaluation")
        if any(call.get("model") != model or call.get("sampling") != sampling for call in raw["model_calls"]):
            raise ValueError("Model-call configuration differs from source manifest")
        if raw["completion"] != old["termination"] or raw["cost"] != old["cost"]:
            raise ValueError("Source evaluation termination or cost differs from raw episode")
        rows.append((raw, old, episodes[index]["expected"], raw_path, raw_hash))
    expected_totals = {"terminal_successes": sum(old["terminal_success"] for _, old, *_ in rows),
                       "strict_passes": sum(old["strict_pass"] for _, old, *_ in rows),
                       "runtime_errors": sum("ERROR" in raw["completion"]["stop_reason"] for raw, *_ in rows)}
    if any(summary[key] != value for key, value in expected_totals.items()):
        raise ValueError("Source summary totals disagree with saved rows")
    return manifest, rows, inputs


def rescore(run_dir, output_dir):
    run_dir, output_dir = Path(run_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError("Reassessment requires a new output directory")
    source, rows, inputs = _load_source(run_dir)
    verifier = current_provenance({"source_run_dir": str(run_dir), "source_inputs_sha256": inputs,
                                   "original_protocol": source["config"]})
    results, evaluations = [], []
    for index, (raw, old, expected, raw_path, raw_hash) in enumerate(rows):
        new = evaluate(raw, expected)
        new.update(scope=SCOPE, new_model_calls=0, task_id=raw["task_id"], source_episode=str(raw_path),
                   raw_episode_sha256=raw_hash, source_evaluation_sha256=inputs[str(run_dir / f"{index}.evaluation.json")],
                   cost_scope="ORIGINAL_EPISODE")
        evaluations.append(new)
        old_predicates = {row["predicate_id"]: row["verdict"] for row in old["predicates"]}
        new_predicates = {row["predicate_id"]: row["verdict"] for row in new["predicates"]}
        changed = [{"predicate_id": key, "old": old_predicates.get(key), "new": new_predicates.get(key)}
                   for key in sorted(old_predicates.keys() | new_predicates.keys())
                   if old_predicates.get(key) != new_predicates.get(key)]
        fields = ("terminal_success", "strict_pass", "evaluation_valid", "predicates")
        results.append({"task_id": raw["task_id"], "source_episode": str(raw_path), "raw_episode_sha256": raw_hash,
                        "old": {key: old[key] for key in fields}, "new": {key: new[key] for key in fields},
                        "changed_verdicts": changed})
    # Validate and evaluate all rows before creating any derived artifact. Originals remain read-only.
    output_dir.mkdir(parents=True, exist_ok=False)
    save(output_dir / "manifest.json", verifier | {"scope": SCOPE, "new_model_calls": 0})
    for index, result in enumerate(evaluations):
        save(output_dir / f"{index}.evaluation.json", result)
    summary = {"scope": SCOPE, "new_model_calls": 0, "source_run_dir": str(run_dir),
               "source_scope": SOURCE_SCOPE, "source_variant": source["variant"],
               "source_model": source["model_config"]["model"], "episodes": len(rows),
               "source_inputs_sha256": inputs, "results": results,
               "old_terminal_successes": sum(row["old"]["terminal_success"] for row in results),
               "new_terminal_successes": sum(row["new"]["terminal_success"] for row in results),
               "old_strict_passes": sum(row["old"]["strict_pass"] for row in results),
               "new_strict_passes": sum(row["new"]["strict_pass"] for row in results),
               "interpretation": "Current verifier decisions on unchanged saved trajectories; no new Agent run or model improvement."}
    save(output_dir / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Original model_batch variant directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = rescore(args.run_dir, args.output_dir)
    print(json.dumps({key: value for key, value in summary.items() if key not in {"results", "source_inputs_sha256"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
