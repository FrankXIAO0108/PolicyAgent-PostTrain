"""Controlled comparisons of verified runs and source-bound paper reproductions."""
import csv
import io
import statistics
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from contracts.json_io import canonical
from contracts.provenance import digest
from research_infra.tracker import field, read_run, run_locations, save_json, sha256, write_new


def _design(config):
    controls = deepcopy(config["settings"])
    levels = {}
    for path in sorted(config["factors"]):
        levels[path] = field(controls, path)
        parent, _, key = path.rpartition(".")
        del (field(controls, parent) if parent else controls)[key]
    return controls, levels


def _completed_run(root, run_id):
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("Invalid run ID")
    paths = iter(run_locations(root, run_id))
    path = next(paths, None)
    if path is None:
        raise ValueError(f"No research run with ID {run_id}")
    run = read_run(path)
    for other in paths:
        if read_run(other) != run:
            raise ValueError(f"Conflicting archives for run {run_id}")
    if run["status"] != "COMPLETED":
        raise ValueError("Expected a completed run")
    return run["manifest"], run["result"], path


def compare(root, run_ids):
    """Use one observation per variant/seed, and identical seed sets across variants."""
    run_ids = list(run_ids)
    if not run_ids or len(set(run_ids)) != len(run_ids):
        raise ValueError("Nonempty distinct run IDs required")
    design = None
    baseline_levels = {}
    groups = defaultdict(dict)
    observations = []
    names = None
    for run_id in sorted(run_ids):
        manifest, result, _ = _completed_run(root, run_id)
        config = manifest["config"]
        controls, levels = _design(config)
        binding = {k: config[k] for k in ("study", "kind", "hypothesis")}
        binding.update(factors=sorted(levels), controls=controls, source=manifest["source"],
                       upstream_commit=manifest["upstream_commit"])
        if design is None:
            design = binding
        if canonical(binding) != canonical(design):
            raise ValueError("Different study, implementation or controlled settings")
        variant, seed = config["variant"], config["seed"]
        if baseline_levels.setdefault(variant, levels) != levels or seed in groups[variant]:
            raise ValueError("Variant settings changed or seed was counted twice")
        values = {**result["metrics"], "run.runtime_seconds": result["runtime_seconds"],
                  "run.cost_usd": result["cost_usd"]}
        if "resources" in result:
            for name in ("process_cpu_seconds", "tree_rss_sampled_peak_bytes", "estimated_compute_cost_usd"):
                values["run." + name] = result["resources"][name]
        if names is None:
            names = sorted(values)
        if sorted(values) != names:
            raise ValueError("Inconsistent metric set")
        groups[variant][seed] = values
        observations.append({
            "run_id": run_id, "variant": variant, "seed": seed, "values": values,
            "config_sha256": manifest["config_sha256"], "result_sha256": result["result_sha256"],
            "artifacts": result["artifacts"],
        })
    if len({canonical(level) for level in baseline_levels.values()}) != len(baseline_levels):
        raise ValueError("Distinct variants require distinct independent settings")
    seed_sets = {tuple(sorted(runs)) for runs in groups.values()}
    if len(seed_sets) != 1:
        raise ValueError("Unpaired seed sets")
    seeds, = seed_sets
    paired_seeds = {metric: [seed for seed in seeds if all(g[seed][metric] is not None for g in groups.values())]
                    for metric in names}
    rows = []
    for variant, runs in sorted(groups.items()):
        for metric in names:
            measured_seeds = [seed for seed in seeds if runs[seed][metric] is not None]
            observed = [runs[seed][metric] for seed in measured_seeds]
            paired = paired_seeds[metric]
            rows.append({"variant": variant, "metric": metric, "n": len(observed),
                         "runs": len(runs), "mean": statistics.mean(observed) if observed else None,
                         "sample_sd": statistics.stdev(observed) if len(observed) > 1 else None,
                         "measured_seeds": measured_seeds, "paired_seeds": paired.copy(),
                         "paired_mean": statistics.mean(runs[seed][metric] for seed in paired) if paired else None})
    return {"schema_version": "research-comparison-v1", "design": design, "levels": baseline_levels,
            "runs": observations, "statistics": rows}


def export_table(report, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    # Rename the entire prepared artifact set; a formatting failure never
    # publishes a partial comparison directory.
    # Inherit the user's normal directory ACL. Windows mkdtemp's private
    # ACL would follow the renamed report and lock out the project reader.
    stage = output.parent / (".comparison-" + uuid4().hex)
    stage.mkdir()
    try:
        _write_table(report, stage)
        stage.rename(output)
    finally:
        if stage.exists():
            for name in ("comparison.json", "comparison.csv", "comparison.md"):
                (stage / name).unlink(missing_ok=True)
            stage.rmdir()


def _write_table(report, output):
    save_json(output / "comparison.json", report)
    columns = ("variant", "metric", "n", "runs", "mean", "sample_sd", "measured_seeds", "paired_seeds", "paired_mean")
    rows = report["statistics"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    write_new(output / "comparison.csv", stream.getvalue().encode("utf-8"))

    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["# " + report["design"]["study"], "", report["design"]["hypothesis"], "",
             "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(row[col]) for col in columns) + " |" for row in rows]
    lines += ["", "## Run evidence", ""]
    lines += [f"- {row['variant']} · seed {row['seed']} · {row['run_id']}" for row in report["runs"]]
    write_new(output / "comparison.md", ("\n".join(lines) + "\n").encode())


def register_paper(root, record, runs_root):
    """An immutable revision. Results have to reference completed local run IDs."""
    required = {"title", "url", "method", "original_hypothesis", "original_setting",
                "original_reported_results", "reproduction_configuration", "differences",
                "reproduction_results", "our_extensions", "unverified_claims", "our_conclusions"}
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError(f"Expected paper fields: {sorted(required)}")
    if not all(isinstance(record[k], str) and record[k].strip() for k in (
            "title", "url", "method", "original_hypothesis", "original_setting")):
        raise ValueError("Paper identity, hypothesis and setting are required")
    url = urlparse(record["url"])
    if url.scheme not in {"https", "http"} or not url.hostname:
        raise ValueError("A paper source URL is required")
    for k in ("original_reported_results", "differences", "unverified_claims", "our_conclusions"):
        if not isinstance(record[k], list) or not all(isinstance(t, str) and t for t in record[k]):
            raise ValueError(f"{k} must contain textual statements")
    if not isinstance(record["reproduction_configuration"], dict):
        raise ValueError("Reproduction configuration must be an object")
    refs = {}
    for k in ("reproduction_results", "our_extensions"):
        if not isinstance(record[k], list):
            raise ValueError("Local results require a list of evidence references")
        for item in record[k]:
            if not isinstance(item, dict) or set(item) != {"run_id", "metric"}:
                raise ValueError("Local result requires run_id and metric")
            run_id = item["run_id"]
            if not isinstance(run_id, str) or run_id not in refs:
                manifest, result, directory = _completed_run(runs_root, run_id)
                refs[run_id] = {"result_sha256": sha256(directory / "result.json"),
                                "metrics": result["metrics"], "config_sha256": manifest["config_sha256"]}
            if refs[run_id]["metrics"].get(item["metric"]) is None:
                raise ValueError("Local paper result lacks a measured metric")
    if record["our_conclusions"] and not refs:
        raise ValueError("Local conclusions require local run evidence")
    entry = {"schema_version": "paper-reproduction-v1", "record": record, "evidence": refs}
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / (digest(entry) + ".json")
    save_json(path, entry)
    return path
