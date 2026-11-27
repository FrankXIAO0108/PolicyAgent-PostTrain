"""Require comparable frozen protocols before presenting cross-run model results."""
from copy import deepcopy
from pathlib import Path

from goalbench.io import read, sha, file_sha


def compare(paths, system=None, ids=None):
    records = []
    protocol = None
    for path in paths:
        root = Path(path)
        for name, digest in read(root / "checksums.json").items():
            if file_sha(root / name) != digest:
                raise ValueError("Submission evidence hash changed")
        envelope = read(root / "plan.json")
        if sha(envelope["plan"]) != envelope["sha256"]:
            raise ValueError("Plan digest invalid")
        view = deepcopy(envelope["plan"])
        chosen_systems = [system] if system else view["systems"]
        chosen_ids = set(ids or [t["id"] for t in view["tasks"]])
        view["systems"] = chosen_systems
        view["tasks"] = [t for t in view["tasks"] if t["id"] in chosen_ids]
        view["order"] = [r for r in view["order"] if r["system"] in chosen_systems and r["task_id"] in chosen_ids]
        if not view["order"] or {t["id"] for t in view["tasks"]} != chosen_ids:
            raise ValueError("Missing comparison tasks/system")
        config = view["model_config"]
        # Rates may differ by model. Agent sampling, endpoint, tokens and run
        # budgets must remain identical. Model/price are the experimental axis.
        if config:
            for key in ("model", "provider_revision", "conservative_input_usd_per_million", "conservative_output_usd_per_million", "max_calls", "budget_usd"):
                config.pop(key, None)
        digest = sha(view)
        if protocol and digest != protocol:
            raise ValueError("Runs differ outside the model/rate axis")
        protocol = digest
        selected_scores = [r for r in read(root / "scores.json") if r["system"] in chosen_systems and r["task_id"] in chosen_ids]
        if len(selected_scores) != len(view["order"]) or any(r["checks"]["terminal"]["status"] == "ERROR" for r in selected_scores):
            raise ValueError("Financial/runtime incomplete comparison cannot be causally compared")
        from goalbench.reporting import summarize
        records.append({"model_config": envelope["plan"]["model_config"],
                        "mode": read(root / "manifest.json")["mode"], "summary": summarize(selected_scores),
                        "plan_sha256": envelope["sha256"]})
    if len({r["mode"] for r in records}) != 1:
        raise ValueError("Scripted and real model experiments cannot be combined")
    return {"protocol_sha256": protocol, "records": records, "scope": "Per-metric comparison, no composite reward",
            "financial_note": "Batch USD/call caps may differ; every selected sample must complete. Per-episode token/step budgets identical."}
