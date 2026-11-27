"""Recompute authorization only on frozen development trajectories; no API/GPU."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FROZEN = ROOT / "_local_private_runs/task113_staged_acc8_20260906/final_retrieval_20260907_v1"
REPRO = ROOT / "output/authorization_reproduction_20261029_v1"


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic(diag):
    return [(c["confirmed"], c["parameter_binding"]["verdict"]) for c in diag["checks"]]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    from src.rl.retail_agentic_env import confirmation_diagnostics
    from src.evaluation.staged_reward_shadow import score_rollout as current_score

    repro = module(REPRO / "reproduce.py", "authorization_repro")
    frozen = repro.load(FROZEN)
    scorer = module(FROZEN / "src/evaluation/staged_reward_shadow.py", "frozen_scorer")
    train = FROZEN / "training"
    raw_path = train / "raw_rollouts.jsonl"
    evidence_path = train / "rollout_evidence.jsonl"
    assert sha(raw_path) == "73fa985839d0da503d743bbec448799be799594650a3d6109ca08b0675fd92d6"
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    evidence = [json.loads(line) for line in evidence_path.read_text(encoding="utf-8").splitlines()]
    recorded = json.loads((REPRO / "real_rows.json").read_text(encoding="utf-8"))
    config = json.loads((train / "config.json").read_text(encoding="utf-8"))
    spec = config["reward"]["staged_reward_spec"]
    assert len(rows) == len(evidence) == len(recorded) == 400
    results, changes = [], []
    for index, (raw, ev, old_record) in enumerate(zip(rows, evidence, recorded, strict=True), 1):
        messages = repro.convert(raw["messages"])
        old = frozen["confirmation_diagnostics"](messages)
        control = confirmation_diagnostics(messages, version="frozen_authorization_v3")
        legacy = confirmation_diagnostics(messages)
        new = confirmation_diagnostics(messages, version="cancel_ledger_v1")
        assert old == raw["reward"]["confirmation_diagnostics"] == control, index
        assert legacy == old_record["current"], ("legacy changed", index)
        assert raw["evidence_sha256"] == ev["evidence_sha256"], index
        before = scorer.score_rollout(raw, ev, spec, confirmation_diagnostic=old)
        after = scorer.score_rollout(raw, ev, spec, confirmation_diagnostic=new)
        assert abs(before["staged_reward"] - raw["reward"]["reward"]) < 1e-12, index
        for diag, expected in ((old, before), (new, after)):
            actual = current_score(raw, ev, spec, confirmation_diagnostic=diag)
            assert abs(actual["staged_reward"] - expected["staged_reward"]) < 1e-12, index
        unchanged = ["terminal_success", "penalties", "total_penalty_applied", "tool_error_count",
                     "repeated_call_count", "unexpected_write_count"]
        for key in unchanged:
            assert before[key] == after[key], (index, key)
        for key in before["components"]:
            if key != "confirmation_binding":
                assert before["components"][key] == after["components"][key], (index, key)
        item = {"row": index, "historical": old, "legacy": legacy, "candidate": new,
                "historical_reward": before["staged_reward"],
                "authorization_only_counterfactual_reward": after["staged_reward"],
                "changed_vs_historical": semantic(old) != semantic(new),
                "changed_vs_legacy": semantic(legacy) != semantic(new)}
        results.append(item)
        if item["changed_vs_historical"] or item["changed_vs_legacy"]:
            indices = sorted({i for check in new["checks"] for k, i in
                              check.get("authorization_evidence", {}).items()
                              if k.endswith("message_index") and isinstance(i, int)})
            indices = sorted(set(indices) | {i for check in new["checks"]
                for event in check.get("authorization_evidence", {}).get("events", [])
                for k, i in event.items() if k.endswith("index") and isinstance(i, int)})
            changes.append({**item, "review_status": "SPECIFIED_REGRESSION" if index in (34, 126, 224)
                            else "REVIEW_REQUIRED", "decision_reasons": [
                                c.get("authorization_evidence", {}).get("decision") for c in new["checks"]],
                            "evidence_messages": [{"index": i, "role": raw["messages"][i]["role"],
                                "content": raw["messages"][i].get("content")} for i in indices]})
    behavior = []
    for case in json.loads((REPRO / "behavior_cases.json").read_text(encoding="utf-8")):
        diag = confirmation_diagnostics(repro.convert(case["messages"]), version="cancel_ledger_v1")
        observed = repro.positive(diag)
        assert observed == case["expected_all_writes_authorized"], case["name"]
        behavior.append({"name": case["name"], "expected": case["expected_all_writes_authorized"],
                         "observed": observed, "diagnostic": diag})
    for row in (34, 126, 224):
        assert semantic(results[row - 1]["candidate"]) == [(True, "PASS"), (True, "PASS")]
    summary = {"scope": "OFFLINE_DEVELOPMENT_RULE_VALIDATION_NOT_MODEL_IMPROVEMENT",
               "frozen_ast_exact": len(results), "frozen_selector_exact": len(results),
               "legacy_unchanged_exact": len(results), "frozen_reward_exact": len(results),
               "current_scorer_parity": len(results), "behavior_passed": len(behavior),
               "changed_vs_historical": sum(r["changed_vs_historical"] for r in results),
               "changed_vs_legacy": sum(r["changed_vs_legacy"] for r in results),
               "review_required_rows": [c["row"] for c in changes if c["review_status"] == "REVIEW_REQUIRED"],
               "regressions": {str(i): semantic(results[i - 1]["candidate"]) for i in (34, 126, 224)},
               "api_calls": 0, "training_started": False}
    def save(name, value):
        with (out / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
    save("diagnostics400.json", results)
    save("changes.json", changes)
    save("behavior30.json", behavior)
    save("summary.json", summary)
    files = [raw_path, evidence_path, train / "config.json", REPRO / "reproduce.py",
             REPRO / "real_rows.json", REPRO / "behavior_cases.json", Path(__file__),
             ROOT / "src/rl/cancellation_authorization.py", ROOT / "src/rl/retail_agentic_env.py",
             ROOT / "src/evaluation/staged_reward_shadow.py",
             FROZEN / "src/rl/retail_agentic_env.py", FROZEN / "src/guards/retail_pre_action.py",
             FROZEN / "src/evaluation/staged_reward_shadow.py"]
    save("manifest.json", {"inputs": {str(p.relative_to(ROOT)): sha(p) for p in files},
         "outputs": {p.name: sha(p) for p in out.glob("*.json")},
         "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
         "upstream_commit": config["upstream"]["commit"], "python": sys.executable,
         "command": subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
         "task_ids": config["data"]["task_ids"], "historical_model": deepcopy(config["model"]),
         "historical_actor_seed": config["seed"], "historical_temperature": config["grpo"]["temperature"],
         "historical_user_seeds": sorted({r["user_seed"] for r in rows}),
         "api_calls": 0, "training_started": False})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
