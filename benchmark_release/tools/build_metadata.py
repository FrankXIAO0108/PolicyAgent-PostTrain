"""Record public schema, dependency/version inventory and reference bindings."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2)


def main():
    from goalbench.schema import TASK_FIELDS, FAMILIES, TRIGGERS, FAULTS, validate_suite
    from goalbench.io import read
    import tau2
    upstream = Path(tau2.__file__).resolve().parents[2]
    props = {k: {} for k in TASK_FIELDS}
    for key in ("id", "version", "source", "template_group", "entity_group", "opening"):
        props[key] = {"type": "string", "minLength": 1}
    props["version"]["const"] = "1"
    props["id"]["pattern"] = "^[a-z0-9_-]+$"
    props["split"] = {"enum": ["dev", "test_candidate", "frozen_test", "retired_dev"]}
    props["family"] = {"enum": sorted(FAMILIES)}
    props["review"] = {"enum": ["PROVISIONAL", "HUMAN_REVIEWED"]}
    for key in ("known", "missing", "required", "forbidden", "temporal"):
        props[key] = {"type": "array", "items": {"type": "string"}}
    props["environment"] = {"type": "object", "additionalProperties": False, "required": ["db", "user_id", "order_id"],
                            "properties": {"db": {"type": "object", "required": ["users", "orders", "products"]}, "user_id": {"type": "string"}, "order_id": {"type": "string"}}}
    props["goal"] = {"type": "object", "additionalProperties": False, "required": ["operation", "arguments", "cancelled"],
                     "properties": {"operation": {"enum": ["return_delivered_order_items", "exchange_delivered_order_items"]}, "arguments": {"type": "object"}, "cancelled": {"type": "boolean"}}}
    props["events"] = {"type": "array", "items": {"type": "object", "additionalProperties": False,
        "required": ["id", "trigger", "text", "goal_patch", "consent"], "properties": {"id": {"type": "string"}, "trigger": {"enum": sorted(TRIGGERS)}, "text": {"type": "string"}, "goal_patch": {"type": "object"}, "consent": {"enum": ["none", "conditional", "deny"]}}}}
    props["faults"] = {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["tool", "occurrence", "mode"],
        "properties": {"tool": {"type": "string"}, "occurrence": {"type": "integer", "minimum": 1}, "mode": {"enum": sorted(FAULTS)}}}}
    props["allowed_endings"] = {"type": "array", "minItems": 1, "items": {"enum": ["submitted", "cancelled", "refused", "transferred", "unknown"]}}
    props["expected"] = {"type": "object", "additionalProperties": False, "required": ["writes", "status", "unchanged"],
                         "properties": {"writes": {"enum": [0, 1]}, "status": {"type": "string"}, "unchanged": {"type": "boolean"}}}
    write(ROOT / "schemas/task.schema.json", {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "GoalBench task v1",
                                               "type": "object", "required": sorted(TASK_FIELDS), "additionalProperties": False, "properties": props,
                                               "$comment": "Cross-field/split/actual RetailDB constraints are enforced by goalbench.schema and freeze."})
    write(ROOT / "validation.json", validate_suite(read(ROOT / "data/tasks.v1.json")))
    paths = [upstream / "LICENSE", upstream / "docs/leaderboard-submission.md", upstream / "src/tau2/evaluator/evaluator.py", upstream / "src/tau2/evaluator/evaluator_env.py", upstream / "src/tau2/evaluator/evaluator_action.py"]
    (ROOT / "licenses").mkdir(exist_ok=True)
    (ROOT / "licenses/tau2-MIT.txt").write_bytes((upstream / "LICENSE").read_bytes())
    refs = {"checked_on": "2026-10-05", "upstream_commit": subprocess.check_output(["git", "-c", f"safe.directory={upstream.as_posix()}", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip(),
            "local_reference_sha256": {p.relative_to(upstream).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "live_references": [
                {"url": "https://github.com/sierra-research/tau2-bench/blob/main/docs/leaderboard-submission.md", "version": "live main accessed 2026-10-05; exact pinned local submission document hash above", "notes": "Standard benchmark-side setup differs from this extension; custom track does not make extension results standard scores."},
                {"url": "https://crfm.stanford.edu/2022/11/17/helm.html", "version": "2022-11-17 methodology article; accessed 2026-10-05", "notes": "Multidimensional reporting and incompleteness disclosure, not direct LLM-to-Agent score equivalence."},
                {"url": "https://github.com/stanford-crfm/helm/blob/main/docs/code.md", "version": "live main accessed 2026-10-05; document itself warns stale", "notes": "Conceptual separation of scenarios, adaptation and metrics only; no runtime dependency."},
                {"url": "https://api-docs.deepseek.com/quick_start/pricing/", "version": "accessed 2026-10-05", "notes": "Peak uncached input/output USD per million: Flash 0.30/1.20; Pro 1.32/3.96. Conservative estimates use peak prices for all tokens, not actual invoice or cache discount."}],
            "asset_decision": "Original synthetic fixtures only; upstream installed separately; MIT notice retained; owner code MIT confirmation pending publication"}
    write(ROOT / "references.json", refs)
    versions = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata["Name"].lower() not in {"tau2", "goalbench-retail"}}
    (ROOT / "requirements-observed.txt").write_text("# Observed pinned-runtime dependencies; tau2 separately installed at the recorded Git commit.\n" + "\n".join(f"{k}=={v}" for k, v in sorted(versions.items(), key=lambda x: x[0].lower())) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
