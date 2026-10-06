"""Offline verification of the legacy Retail baseline's self-excluding JSON digest."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from contracts.json_io import canonical_json_sha256


def baseline_config_digest(config):
    if config.get("name") != "retail_baseline_20_v1" or "baseline_config_sha256" not in config:
        raise ValueError("Unsupported legacy baseline hash contract")
    return canonical_json_sha256({k: v for k, v in config.items() if k != "baseline_config_sha256"})


def _read(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return json.loads(data.decode("utf-8-sig")), {"path": str(path), "sha256": hashlib.sha256(data).hexdigest().upper()}


def verify_baseline_lineage(manifest_path, config_path, upstream_root, task_id):
    manifest, manifest_ref = _read(manifest_path)
    config, config_ref = _read(config_path)
    root = Path(upstream_root).resolve()
    domain = root / "data/tau2/domains/retail"
    tasks, tasks_ref = _read(domain / "tasks.json")
    split, split_ref = _read(domain / "split_tasks.json")
    if (not isinstance(manifest, dict) or not isinstance(config, dict)
            or not isinstance(tasks, list) or any(not isinstance(t, dict) for t in tasks)
            or not isinstance(split, dict) or not isinstance(split.get("train"), list)
            or not isinstance(split.get("test"), list)):
        raise ValueError("Invalid baseline or upstream source schema")
    actual_commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    expected = str(manifest.get("baseline_config_sha256", "")).upper()
    recomputed = baseline_config_digest(config)
    ids = list(map(str, config.get("task_ids", [])))
    train, test = set(map(str, split.get("train", []))), set(map(str, split.get("test", [])))
    source = config.get("source_data", {})
    checks = {
        "frozen_config": config.get("status") == "FROZEN",
        "canonical_digest_matches_manifest": bool(expected) and recomputed == expected,
        "declared_digest_matches_recomputed": str(config["baseline_config_sha256"]).upper() == recomputed,
        "task_scope_matches_manifest": ids == list(map(str, manifest.get("task_ids", []))) and len(ids) == len(set(ids)),
        "upstream_commit_matches": actual_commit == manifest.get("upstream_commit") == config.get("upstream", {}).get("commit"),
        "tasks_file_matches": tasks_ref["sha256"] == str(source.get("tasks_json_sha256", "")).upper(),
        "split_file_matches": split_ref["sha256"] == str(source.get("split_tasks_json_sha256", "")).upper(),
        "selected_scope_is_train": bool(ids) and set(ids) <= train and not set(ids) & test and source.get("source_split") == "train",
        "requested_task_exists": str(task_id) in ids and any(str(t.get("id")) == str(task_id) for t in tasks),
    }
    return {"schema_version": "baseline-lineage-verification-v1", "ready": all(checks.values()),
            "task_id": str(task_id), "checks": checks, "upstream_commit": actual_commit,
            "hash_contract": "canonical-json-utf8-sort-keys-compact-exclude-baseline_config_sha256",
            "expected_config_digest": expected, "recomputed_config_digest": recomputed,
            "config_file_sha256": config_ref["sha256"],
            "verification_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper(),
            "inputs": {"manifest": manifest_ref, "config": config_ref, "tasks": tasks_ref, "split": split_ref},
            "human_review_performed": False, "training_release_authorized": False}
