"""Project extension comparison, independent of training data export."""
import json
import sys
from contracts.provenance import provenance, save
from evaluation.aftersales import evaluate
from evaluation.scenarios import CASES, run_case

def batch(config_path, output, *, candidate_exporter=None):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if config["scope"] != "PROJECT_EXTENSION_DEVELOPMENT_NOT_MODEL_BENCHMARK" or config["model"] != "offline-probe":
        raise ValueError("Probe batch requires its explicit engineering scope")
    if len(set(config["cases"])) != len(config["cases"]):
        raise ValueError("Duplicate case IDs")
    if set(config["cases"]) - CASES or config["trials"] != 1:
        raise ValueError("Unknown case or unsupported trial count")
    manifest = provenance(config)
    output.mkdir(parents=True, exist_ok=False)
    manifest.update(command_argv=sys.argv, task_ids=["extension:" + c for c in config["cases"]],
                    agent={"model": config["model"]}, scope=config["scope"])
    save(output / "manifest.json", manifest)
    save(output / "lineage.json", {"usage_role": "DEVELOPMENT", "source_split": "UNKNOWN",
                                   "task_ids": manifest["task_ids"]})
    rows, badcases, exports = [], [], []
    from src.badcases.store import CaseStore
    from evaluation.evidence_adapter import adapt_source
    store = CaseStore(output / "badcases.sqlite3")
    for case in config["cases"]:
        for variant in ("baseline", "controlled"):
            record, expected = run_case(case, variant, config)
            raw = output / f"{case}.{variant}.json"
            save(raw, record)
            result = evaluate(record, expected)
            save(output / f"{case}.{variant}.evaluation.json", {"expected": expected, **result})
            rows.append({"case": case, "variant": variant, **result})
            evidence = adapt_source(raw, format_name="stateful", task_id=record["task_id"],
                                    manifest_path=output / "manifest.json", lineage_path=output / "lineage.json",
                                    include_controls=True)
            imported = store.import_evidence(evidence)
            failures = [p for p in result["predicates"] if p["verdict"] != "PASS"]
            if failures:
                badcases.append({"case": case, "variant": variant, "raw": str(raw),
                                 "pool_cases": imported, "findings": failures,
                                 "root_cause": "UNDETERMINED", "review_status": "PENDING",
                                 "regression_case": "extension:" + case})
            if candidate_exporter and variant == "controlled" and result["strict_pass"] and case == "return_normal":
                exports.append(candidate_exporter(record, raw, output / f"{case}.candidate.json"))
    summary = {"scope": config["scope"], "external_model_calls": 0,
               "cases_per_variant": len(config["cases"]),
               "results": {v: {"terminal_pass": sum(r["terminal_success"] for r in rows if r["variant"] == v),
                                "strict_pass": sum(r["strict_pass"] for r in rows if r["variant"] == v)}
                           for v in ("baseline", "controlled")}, "exports": exports}
    save(output / "summary.json", summary)
    save(output / "comparison.json", rows)
    save(output / "badcases.json", badcases)
    lines = ["# Aftersales controller probe comparison", "", config["scope"], "",
             "Same scripted proposal source; no real model inference, no independent held-out estimate.", "",
             "| Case | Variant | Terminal | Strict | Non-PASS checks |", "|---|---|---|---|---|"]
    for r in rows:
        findings = ", ".join(p["predicate_id"] + ":" + p["verdict"] for p in r["predicates"] if p["verdict"] != "PASS")
        lines.append(f"| {r['case']} | {r['variant']} | {r['terminal_success']} | {r['strict_pass']} | {findings} |")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
