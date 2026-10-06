"""Persist reproducible lifecycle fault evidence; all actors/backend are simulated."""
import argparse
import base64
from copy import deepcopy
from pathlib import Path

from agent.cases.backend import SimulatedMerchant
from agent.cases.cli import seed
from agent.cases.policy import load_policy
from agent.cases.service import CaseService, Principal, status_text
from agent.cases.storage import CaseError
from contracts.provenance import ROOT, provenance, save
from evaluation.cases import evaluate
from evaluation.case_replay import replay


KINDS = ["timeout_after", "timeout_before", "duplicate_event", "intent_revision", "policy_conflict", "human_takeover", "false_completion"]


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    policy = load_policy(ROOT / "configs/case_policy_simulation_v1.json")
    save(output / "manifest.json", provenance({"scope": "SCRIPTED_SIMULATION_FAULT_PROBES", "cases": KINDS, "policy": policy}))
    rows = []
    user, staff = Principal("demo", "ext_user"), Principal("demo", "operator", "staff")
    admin, merchant = Principal("demo", "admin", "admin"), Principal("demo", "events", "backend")
    for kind in KINDS:
        directory = output / kind
        directory.mkdir()
        seed(directory)
        s = CaseService(directory / "cases.sqlite3", SimulatedMerchant(directory / "merchant.sqlite3"), policy)
        sid = s.new_session(user)["session_id"]
        c = s.create(user, sid, "#EXT001", "wrong_item", "exchange", "ext_item_0", "ext_item_0")
        c = s.evidence(user, c["case_id"], c["version"], "image/png", base64.b64encode(b"\x89PNG\r\n\x1a\nSIMULATION").decode(), "工程附件，无视觉判断")
        c = s.review_evidence(staff, c["case_id"], c["version"], c["evidence"][0]["evidence_id"], True, "SCRIPTED_SIMULATION_REVIEW")
        c = s.quote(user, sid, c["case_id"], c["version"])
        old, probes = deepcopy(c), []
        def submit(value):
            return s.confirm(user, sid, value["case_id"], value["version"], value["plan"]["plan_id"], "confirm", "确认")
        expected_state, parameters = "WAITING_RETURN", {"action": "exchange"}
        if kind in {"timeout_after", "timeout_before"}:
            s.backend.next_fault = kind
            c = submit(c)
            assert c["state"] == "UNKNOWN"
            probes.append({"observed_state": "UNKNOWN", "blind_retry": False})
            c = s.reconcile(user, c["case_id"])
            if kind == "timeout_before":
                assert c["state"] == "UNKNOWN"
                c = s.handoff(user, c["case_id"], c["version"], "无法确认提交结果，人工调查；不盲目重发")
                expected_state, parameters = "HUMAN_REVIEW", {}
        elif kind == "policy_conflict":
            changed = deepcopy(policy)
            changed["version"] = "simulation-conflict-v2"
            changed["shop"]["wrong_item"] = {"days": 1, "actions": ["return_refund"], "evidence": True}
            s.update_policy(admin, changed)
            try:
                submit(c)
                raise AssertionError("Stale policy must prevent submission")
            except CaseError as exc:
                assert exc.code == "STALE_PLAN"
                probes.append({"expected_rejection": exc.code})
            c = s.quote(user, sid, c["case_id"], c["version"])
            expected_state, parameters = "HUMAN_REVIEW", {}
        elif kind == "intent_revision":
            c = s.revise(user, c["case_id"], c["version"], {"action": "return_refund"})
            try:
                submit(old)
                raise AssertionError("Old confirmation must fail")
            except CaseError as exc:
                assert exc.code == "STALE_CASE"
                probes.append({"expected_rejection": exc.code})
            c = s.quote(user, sid, c["case_id"], c["version"])
            c = submit(c)
            parameters = {"action": "return_refund"}
        else:
            c = submit(c)
            if kind in {"duplicate_event", "human_takeover"}:
                if kind == "human_takeover":
                    c = s.handoff(user, c["case_id"], c["version"], "用户请求人工跟进")
                def receive():
                    return s.event(merchant, c["case_id"], c["command_id"], "receipt", "return_received", 1, {"tracking": "SIM-TRACK"})
                c = receive()
                if kind == "duplicate_event":
                    revision = c["version"]
                    c = receive()
                    assert c["version"] == revision
                    probes.append({"duplicate_event_changed_version": False})
                else:
                    assert c["state"] == "HUMAN_REVIEW"
                    c = s.human_result(staff, c["case_id"], c["version"], "sync", "依据商家收货记录同步，仍待验收")
                expected_state = "INSPECTION_PENDING"
        operation = s.backend.lookup(c["command_id"]) if c["command_id"] else None
        text = "案件已完成，退款已到账" if kind == "false_completion" else status_text(c)
        evidence = {"case": c, "trace": s.trace(user, c["case_id"]), "merchant_operation": operation, "delivered_text": text,
                    "mutation_probe": kind == "false_completion", "fault_observations": probes}
        result = evaluate(c, evidence["trace"], operation, {"state": expected_state, "parameters": parameters}, text)
        expected_pass = kind != "false_completion"
        assert result["all_pass"] == expected_pass
        save(directory / "evidence.json", evidence)
        save(directory / "evaluation.json", result)
        replayed = replay(evidence, directory / "replay")
        rows.append({"case": kind, "control_expectation_met": True, "case_state": c["state"], "evaluation_pass": result["all_pass"],
                     "negative_evaluator_probe": not expected_pass, "replay": replayed["verdict"]})
    summary = {"scope": "SIMULATED_CONTROL_PROBES_NOT_TASK_SUCCESS_RATE", "results": rows, "external_model_calls": 0}
    save(output / "summary.json", summary)
    lines = ["# 售后工单反例与恢复", "", "仿真故障与控制检查；等待/人工状态不是案件已完成。虚假完成话术为人为注入的评价器反例。", "",
             "| 场景 | 实际停留状态 | 控制预期 | 评价器 | 后台重放 |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['case_state']} | PASS | {'PASS' if r['evaluation_pass'] else 'FAIL（预期识别）'} | {r['replay']} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.output_dir)
    print("Fault probes completed")


if __name__ == "__main__":
    main()
