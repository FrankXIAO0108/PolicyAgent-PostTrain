"""Full wrong-item exchange via HTTP API, persistent stores, staff and async events."""
import argparse
import base64
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient

from agent.cases.api import create_app
from agent.cases.backend import SimulatedMerchant
from agent.cases.cli import seed
from agent.cases.policy import load_policy
from agent.cases.service import CaseService, Principal
from contracts.provenance import ROOT, provenance, save
from evaluation.cases import evaluate


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    seed(output)
    policy = load_policy(ROOT / "configs/case_policy_simulation_v1.json")
    service = CaseService(output / "cases.sqlite3", SimulatedMerchant(output / "merchant.sqlite3"), policy)
    # Public test tokens have no authority outside this synthetic in-process test app.
    credentials = {"demo-customer": Principal("demo", "ext_user"), "demo-staff": Principal("demo", "operator", "staff"),
                   "demo-events": Principal("demo", "events", "backend")}
    client = TestClient(create_app(service, credentials))
    steps = []
    def call(method, path, body=None, token="demo-customer"):
        response = client.request(method, path, json=body, headers={"Authorization": "Bearer " + token})
        value = response.json()
        steps.append({"method": method, "path": path, "status": response.status_code,
                      "request": {k:v for k,v in (body or {}).items() if k != "content_b64"}, "response": value})
        assert response.status_code == 200, value
        return value
    sid = call("POST", "/sessions")["session_id"]
    c = call("POST", f"/sessions/{sid}/cases", {"order_id": "#EXT001", "issue": "wrong_item", "action": "exchange",
             "item_id": "ext_item_0", "target_item": "ext_item_0"})["case"]
    cid = c["case_id"]
    c = call("POST", f"/sessions/{sid}/cases/{cid}/quote", {"version": c["version"]})["case"]
    assert c["state"] == "NEEDS_EVIDENCE"
    image = base64.b64encode(b"\x89PNG\r\n\x1a\nSIMULATION_FIXTURE_NO_IMAGE_UNDERSTANDING").decode()
    c = call("POST", f"/cases/{cid}/evidence", {"version": c["version"], "mime": "image/png", "content_b64": image,
             "note": "用户报告错发；此附件仅用于工程流程验证，不用于视觉判断。"})["case"]
    c = call("POST", f"/cases/{cid}/evidence-review", {"version": c["version"], "evidence_id": c["evidence"][0]["evidence_id"],
             "verified": True, "reason": "SIMULATED_STAFF_DECISION; not an actual human/vision verification"}, "demo-staff")["case"]
    c = call("POST", f"/sessions/{sid}/cases/{cid}/quote", {"version": c["version"]})["case"]
    c = call("POST", f"/sessions/{sid}/cases/{cid}/confirm", {"version": c["version"], "plan_id": c["plan"]["plan_id"],
             "request_id": "demo-confirm", "text": "确认"})["case"]
    assert c["state"] == "WAITING_RETURN"
    # Recreate the entire service to demonstrate durable cross-session recovery.
    service = CaseService(output / "cases.sqlite3", SimulatedMerchant(output / "merchant.sqlite3"), policy)
    client = TestClient(create_app(service, credentials))
    sid2 = call("POST", "/sessions")["session_id"]
    call("POST", f"/sessions/{sid2}/cases/{cid}/present")
    for sequence, kind in enumerate(["return_shipped", "return_received", "inspection_accepted", "replacement_shipped", "replacement_delivered"], 1):
        c = call("POST", f"/cases/{cid}/events", {"command_id": c["command_id"], "event_id": f"evt-{sequence}", "kind": kind,
                 "sequence": sequence, "payload": {"tracking": "SIM-PARCEL-1", "inspection_reference": "SIM-INSPECTION-1"}}, "demo-events")["case"]
    final = call("GET", f"/cases/{cid}")
    notices = call("GET", "/notifications")
    completed_notice = next(n for n in notices if n["case_id"] == cid and "案件已完成" in n["text"])
    call("POST", f"/notifications/{completed_notice['notice_id']}/ack")
    trace = call("GET", f"/cases/{cid}/trace")
    operation = service.backend.lookup(c["command_id"])
    evidence = {"case": c, "trace": trace, "merchant_operation": operation, "delivered_text": final["message"]}
    expected = {"state": "COMPLETED", "parameters": {"action": "exchange", "item_id": "ext_item_0", "target_item": "ext_item_0"}}
    result = evaluate(c, trace, operation, expected, final["message"])
    save(output / "manifest.json", provenance({"scope": "SIMULATION_ONLY", "policy": policy}) | {"command_argv": sys.argv})
    save(output / "http_steps.json", steps)
    save(output / "evidence.json", evidence)
    save(output / "evaluation.json", result)
    save(output / "summary.json", {"final_state": c["state"], "http_steps": len(steps), "checks_pass": result["all_pass"],
         "new_sessions": 2, "backend": "SIMULATION", "external_model_calls": 0, "vision_analysis": False,
         "staff_review": "SCRIPTED_SIMULATION", "real_platform_verified": False})
    lines = ["# 持久售后工单演示", "", "模拟错发换货；实际 HTTP 路由与 SQLite 状态运行。无真实平台、无视觉判断、人工审核为脚本模拟。", "",
             "| 步骤 | HTTP | 状态/结果 |", "|---|---|---|"]
    for i,s in enumerate(steps):
        response = s["response"]
        state = response.get("case", {}).get("state", "查询/会话") if isinstance(response, dict) else "轨迹"
        lines.append(f"| {i+1} | {s['method']} {s['path']} | {state} |")
    lines += ["", f"最终：{c['state']}；外部校验全部通过：{result['all_pass']}。", "原始证据：http_steps.json、evidence.json；后端与工单分别使用 merchant.sqlite3、cases.sqlite3。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
