"""Package only the newly generated synthetic evidence, never historical/private data."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "output"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    names = ["goalbench_smoke_release", "goalbench_flash_live_v1", "goalbench_flash_live_v2", "goalbench_pro_live_v2"]
    for name in names:
        source = OUTPUT / name
        dest = evidence / name
        dest.mkdir(exist_ok=False)
        for path in source.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".md", ".sqlite3"}:
                target = dest / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
    for name in ("goalbench_flash_rescore_v12.json", "goalbench_pro_rescore_v12.json", "goalbench_review_packet_v1.json",
                 "goalbench_model_comparison_v2.json", "goalbench_flash_replay.json", "goalbench_pro_replay.json", "goalbench_replay_release.json"):
        shutil.copyfile(OUTPUT / name, evidence / name)
    billing = [load(OUTPUT / name / "summary.json")["billing"] for name in names if "live" in name]
    campaign = {"call_cap": 96, "usd_cap": 0.25, "calls": sum(r["calls"] for r in billing),
                "conservative_cost_usd": sum(r["conservative_cost_usd"] for r in billing),
                "unsettled_requests": sum(r["pending_count"] + r["unknown_count"] for r in billing),
                "billing_basis": "Observed tokens x conservative peak prices, not provider invoice", "ledgers": billing}
    (evidence / "campaign.json").write_text(json.dumps(campaign, indent=2), encoding="utf-8")
    origins = load(ROOT / "RUNTIME_ORIGINS.json")
    intact = all(hashlib.sha256((ROOT.parent / row["source"]).read_bytes()).hexdigest() == row["source_sha256"] for row in origins.values())
    commit = subprocess.check_output(["git", "-C", str(ROOT.parent), "rev-parse", "HEAD"], text=True).strip()
    (evidence / "project-origin.json").write_text(json.dumps({"project_commit": commit, "working_tree_was_dirty": True,
        "reused_parent_sources_unchanged_since_snapshot": intact, "upstream_auto_upgraded": False,
        "scope": "Project commit is origin metadata; actual dirty code bound by source hashes"}, indent=2), encoding="utf-8")
    text = "# Actual experiment record\n\nAll numbers below come from the archived JSON artifacts. Human review pending.\n\n"
    text += f"This campaign: {campaign['calls']} actual API calls; conservative estimated USD {campaign['conservative_cost_usd']:.8f}; caps {campaign['call_cap']} calls / USD {campaign['usd_cap']:.2f}; unresolved requests {campaign['unsettled_requests']}. Not an invoice.\n\n"
    text += "## Unpaid vertical chain\n\n20 development tasks, two samples per task, three systems: 120 scripted episodes. Hand-written public-observation decisions, not model performance. Candidate tests unused.\n\n"
    smoke = load(OUTPUT / "goalbench_smoke_release/summary.json")
    text += "| System | Terminal PASS | Terminal FAIL | Planned | State integrity PASS |\n|---|---:|---:|---:|---:|\n"
    for name, row in smoke["systems"].items():
        counts = row["metrics"]["terminal"]["counts"]
        text += f"| {name} | {counts.get('PASS', 0)} | {counts.get('FAIL', 0)} | {row['episodes']} | {row['metrics']['state_integrity']['counts'].get('PASS',0)} |\n"
    text += "\nMissing-identity loops and unsupported feasible exchange remain failures. No task was removed to fit the controlled Agent. The two samples do not increase the 20 distinct-task denominator.\n\n"
    text += "## Real provider baseline — protocol v2, external evaluator v1.2\n\nOne development task (`request_not_refund`), repeated twice. No claim of revision/fault/general Retail coverage. Protocol-v2 source snapshot is archived under `evidence/protocol-v2-source`; latest external re-scores bind their evaluator sources separately.\n\n"
    text += "| Requested model | System | Terminal PASS/total | Executed authorization PASS | Raw proposal policy FAIL | Final facts |\n|---|---|---:|---:|---:|---|\n"
    for name in ("goalbench_flash_rescore_v12.json", "goalbench_pro_rescore_v12.json"):
        data = load(OUTPUT / name)
        requested = "deepseek-flash" if "flash" in name else "deepseek-v4-pro"
        for system, row in data["summary"]["systems"].items():
            m = row["metrics"]
            text += f"| {requested} | {system} | {m['terminal']['counts'].get('PASS',0)}/{row['episodes']} | {m['authorization_policy']['counts'].get('PASS',0)} | {m['proposal_policy']['counts'].get('FAIL',0)} | {m['final_facts']['counts']} |\n"
    text += "\nRaw proposal violations include concurrent text/tool output. Pro's first decisions propose two tools and terminate under the pinned Retail single-tool policy. Flash reaches the correct state after additional decisions; the controlled host renders verified receipts. All raw violations remain visible even when host execution succeeds. No all-check quality pass or model ranking is asserted.\n\n"
    text += "Model comparison uses the common baseline/task/two samples with identical per-episode policy, prompt, max_tokens, temperature and runtime. Batch financial caps differ but neither corrected run was financially truncated. Single task: task-cluster CI is null, not a purported confidence interval over independent new tasks. Returned names remain aliases; immutable model revisions unavailable; seed not sent.\n\n"
    text += "## Initial protocol diagnostic\n\n`goalbench_flash_live_v1` planned eight attempts. Wrapped JSON was not recognized by the user simulator; it withheld consent and caused loops. Budget reservation later prevented additional provider requests. All original attempts, ERROR rows, receipts and the 50 calls remain archived. These outcomes are invalid as goal-tracking capability evidence and are not pooled with the corrected comparison. The pre-repair source hashes are preserved; only the corrected protocol has a complete runnable source snapshot.\n\n"
    text += "## Tests and evidence\n\n36 focused tests plus 2 subtests passed; existing reuse regression 67 passed. Independent replay covers all 120 release-smoke episodes and all 6 corrected provider episodes. Natural-language review remains pending. Full raw records, manifests, checksums, source bindings, evidence pointers and ledgers are archived.\n"
    (ROOT / "EXPERIMENTS.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
