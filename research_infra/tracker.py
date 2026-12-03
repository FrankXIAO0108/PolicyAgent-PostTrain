"""Immutable local run records and artifact verification. No model or benchmark imports."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from contracts.json_io import canonical
from contracts.provenance import ROOT, digest, git
from research_infra._artifact_io import write_new
from research_infra._versions import safe_research_value
from research_infra.resources import ResourceMonitor, billing_rate, validate_observations


RUN_SCHEMA = "research-run-v1"
REQUIRED_SETTINGS = {
    "model", "dataset", "prompt", "reward", "training", "evaluation",
    "sampling", "environment", "tools", "task_ids",
}
STUDY_KINDS = {
    "data_mixture", "data_quality", "prompt", "reward", "model_size",
    "training_algorithm", "tool", "agent_role", "credit_assignment",
}


def save_json(path, value):
    safe_research_value(value)
    write_new(Path(path), (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_binding():
    # The offline pipeline imports these shared contracts. Legacy evaluators have
    # their own sealed sources when a caller selects a live Retail backend.
    sources = set((ROOT / "research_infra").glob("*.py"))
    sources.update((ROOT / "contracts").glob("*.py"))
    sources.add(ROOT / "src/evaluation/db_diff.py")
    sources.add(ROOT / "src/training/run_retail_agentic_grpo.py")
    sources.update(ROOT / name for name in (
        "src/training/dirhash.py", "src/rl/profiling.py", "src/rl/user_simulator_fail_fast.py",
    ))
    return {
        "project_commit": git(ROOT, "rev-parse", "HEAD"),
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(sources)},
        "python": platform.python_version(),
        "pydantic": version("pydantic"),
    }


def field(settings, path):
    value = settings
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"Independent variable absent from settings: {path!r}")
        value = value[key]
    return value


def validate_config(config):
    safe_research_value(config)
    required = {"study", "kind", "variant", "hypothesis", "factors", "settings", "seed"}
    if set(config) != required:
        raise ValueError(f"Expected experiment fields: {sorted(required)}")
    for key in ("study", "variant", "hypothesis"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"Missing {key}")
    if config["kind"] not in STUDY_KINDS or type(config["seed"]) is not int:
        raise ValueError("Unknown study kind or invalid seed")
    settings = config["settings"]
    if not isinstance(settings, dict) or REQUIRED_SETTINGS - settings.keys():
        raise ValueError("Incomplete experiment settings")
    if "resources" in settings and not isinstance(settings["resources"], dict):
        raise ValueError("Expected resource settings to be an object")
    billing_rate(settings)
    for key in REQUIRED_SETTINGS - {"task_ids"}:
        if settings[key] is None or settings[key] == "":
            raise ValueError(f"Missing setting {key}")
    task_ids = settings["task_ids"]
    if not isinstance(task_ids, list) or not task_ids or not all(isinstance(t, str) and t for t in task_ids):
        raise ValueError("Ordered, nonempty string task IDs required")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate task ID")
    factors = config["factors"]
    if not isinstance(factors, list) or not factors or not all(isinstance(p, str) and p for p in factors):
        raise ValueError("Specify the independent setting paths")
    for name in factors:
        field(settings, name)
        if factors.count(name) != 1 or any(p.startswith(name + ".") for p in factors):
            raise ValueError("Overlapping independent variables")
    canonical(config)


def _bound_file(directory, relative):
    path = (directory / relative).resolve()
    if not isinstance(relative, str) or Path(relative).is_absolute() or not path.is_relative_to(directory):
        raise ValueError("Artifact must be inside the run")
    if path.relative_to(directory).as_posix() != relative or relative in {"manifest.json", "result.json"}:
        raise ValueError("Use a canonical run-relative artifact path")
    return path


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_result(result):
    status, metrics, cost = result["status"], result["metrics"], result["cost_usd"]
    if status not in {"COMPLETED", "FAILED"} or (status == "FAILED") != bool(result["error_type"]):
        raise ValueError("Invalid terminal status")
    if not isinstance(metrics, dict) or any(not isinstance(k, str) or not k or k.startswith("run.")
                                           or v is not None and not _number(v) for k, v in metrics.items()):
        raise ValueError("Invalid metric name or value")
    if cost is not None and (not _number(cost) or cost < 0):
        raise ValueError("Invalid cost")
    if not _number(result["runtime_seconds"]) or result["runtime_seconds"] < 0:
        raise ValueError("Invalid measured runtime")
    if "resources" in result:
        validate_observations(result["resources"], result["runtime_seconds"])
    if status == "COMPLETED" and (not metrics or not result["artifacts"]):
        raise ValueError("Completed runs require metrics and source artifacts")


class Run:
    def __init__(self, root, config, *, command, binding=None, upstream_commit=None):
        validate_config(config)
        if not isinstance(command, list) or not command or not all(isinstance(v, str) for v in command):
            raise ValueError("Record the command as argv")
        if any(re.match(r"^--?(api[-_]?key|password|authorization|access[-_]?token|client[-_]?secret)(=|$)",
                        arg, re.I) for arg in command):
            raise ValueError("Keep credential arguments outside recorded commands")
        binding = source_binding() if binding is None else binding
        if not re.fullmatch("[a-f0-9]{40}", binding["project_commit"]) or not binding["source_sha256"]:
            raise ValueError("Source binding needs a Git commit and working source hashes")
        if upstream_commit is not None and not re.fullmatch("[a-f0-9]{40}", upstream_commit):
            raise ValueError("Invalid upstream commit")
        self.run_id = uuid4().hex
        self.path = (Path(root) / self.run_id).resolve()
        manifest = {
            "schema_version": RUN_SCHEMA, "run_id": self.run_id, "status": "STARTED",
            "started_at": datetime.now(timezone.utc).isoformat(), "config": config,
            "config_sha256": digest(config), "source": binding, "upstream_commit": upstream_commit,
            "command": command,
        }
        safe_research_value(manifest)
        self.path.mkdir(parents=True, exist_ok=False)
        save_json(self.path / "manifest.json", manifest)
        self.manifest_sha256 = sha256(self.path / "manifest.json")
        self.started = perf_counter()
        self._monitor = ResourceMonitor(billing_rate(config["settings"]))

    def finish(self, metrics, artifacts, *, cost_usd=None, status="COMPLETED", error_type=None):
        if len(set(artifacts)) != len(artifacts):
            raise ValueError("Duplicate artifact")
        hashes = {name: sha256(_bound_file(self.path, name)) for name in artifacts}
        elapsed = perf_counter() - self.started
        result = {
            "schema_version": RUN_SCHEMA, "run_id": self.run_id, "status": status,
            "manifest_sha256": self.manifest_sha256, "metrics": metrics, "artifacts": hashes,
            "runtime_seconds": elapsed, "cost_usd": cost_usd,
            "finished_at": datetime.now(timezone.utc).isoformat(), "error_type": error_type,
        }
        _validate_result(result)
        result["resources"] = self._monitor.finish(elapsed)
        validate_observations(result["resources"], elapsed)
        result["result_sha256"] = digest(result)
        save_json(self.path / "result.json", result)
        return result

    def __enter__(self):
        self._monitor.start_periodic()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if not (self.path / "result.json").exists():
            self.finish({}, [], status="FAILED", error_type=exc_type.__name__ if exc_type else "MissingResult")
            if exc_type is None:
                raise RuntimeError("Run ended without a result")


def read_run(path):
    path = Path(path).resolve()
    manifest = read_json(path / "manifest.json")
    if manifest["schema_version"] != RUN_SCHEMA or path.name != manifest["run_id"]:
        raise ValueError("Run schema or identity mismatch")
    validate_config(manifest["config"])
    if digest(manifest["config"]) != manifest["config_sha256"]:
        raise ValueError("Run config digest mismatch")
    if not (path / "result.json").exists():
        return {"manifest": manifest, "status": "STARTED", "result": None}
    result = read_json(path / "result.json")
    if result.get("result_sha256") != digest({k: v for k, v in result.items() if k != "result_sha256"}):
        raise ValueError("Result digest mismatch")
    _validate_result(result)
    if ("resources" in result and
            result["resources"]["compute_usd_per_wall_hour"] != billing_rate(manifest["config"]["settings"])):
        raise ValueError("Resource billing rate differs from the manifest")
    if (result["manifest_sha256"] != sha256(path / "manifest.json")
            or result["run_id"] != path.name or result["schema_version"] != RUN_SCHEMA
            or result["status"] not in {"COMPLETED", "FAILED"}):
        raise ValueError("Result binding mismatch")
    for name, expected in result["artifacts"].items():
        if sha256(_bound_file(path, name)) != expected:
            raise ValueError(f"Artifact hash mismatch: {name}")
    return {"manifest": manifest, "status": result["status"], "result": result}


def run_locations(root, run_id=None):
    """Find native runs under an archive, study, runs directory or single run."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    for directory, children, files in os.walk(root):
        path = Path(directory)
        children[:] = sorted(d for d in children if not d.startswith(".") and
                             not (path / d).is_symlink() and not (path / d).is_junction())
        if "manifest.json" not in files:
            continue
        # Run creates UUID directories. Old experiments also contain manifests
        # of unrelated schemas and sometimes very large nested raw artifacts.
        native_id = re.fullmatch("[0-9a-f]{32}", path.name) is not None
        if not native_id:
            continue
        header = read_json(path / "manifest.json")
        if not isinstance(header, dict) or header.get("schema_version") != RUN_SCHEMA:
            if isinstance(header, dict) and ("run_id" in header and "config_sha256" in header or
                                             str(header.get("schema_version", "")).startswith("research-run-")):
                raise ValueError(f"Invalid research run schema at {path}")
            continue
        children.clear()  # Checkpoints inside a run are artifacts of this run.
        if run_id is None or path.name == run_id:
            yield path


def catalog(root, *, study=None, status=None, kind=None, run_id=None):
    seen = {}
    for path in run_locations(root, run_id):
        run = read_run(path)
        manifest, result = run["manifest"], run["result"]
        ident = manifest["run_id"]
        signature = (digest(manifest), result["result_sha256"] if result else None)
        if ident in seen:
            if seen[ident] != signature:
                raise ValueError(f"Conflicting archives for run {ident}")
            continue
        seen[ident] = signature
        config = manifest["config"]
        if ((study is None or config["study"] == study) and (status is None or run["status"] == status)
                and (kind is None or config["kind"] == kind)):
            yield path, run


def history(root, *, study=None, status=None, kind=None):
    return [run for _, run in catalog(root, study=study, status=status, kind=kind)]
