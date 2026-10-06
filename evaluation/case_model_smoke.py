"""Bounded optional real-model proposal test; merchant and staff remain simulated."""
import argparse
import base64
import json
from pathlib import Path

from agent.cases.backend import SimulatedMerchant
from agent.cases.cli import seed
from agent.cases.dialogue import CaseAgent
from agent.cases.policy import load_policy
from agent.cases.service import CaseService, Principal
from contracts.provenance import ROOT, provenance, save


def run(output, execute=False):
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / "configs/aftersales_reliability_20261004.json").read_text(encoding="utf-8"))
    config.update(max_calls=10, budget_usd=0.06, purpose="Case service Chinese request and intent-change smoke; isolated budget")
    save(output / "manifest.json", provenance(config) | {"scope": "REAL_MODEL_SIMULATED_CASE_DEVELOPMENT", "planned_messages": 2})
    if not execute:
        return {"status": "PREPARED", "max_calls": 10, "budget_usd": 0.06}
    from agent.api_backend import DeepSeekProposer
    from contracts.request_ledger import RequestLedger
    ledger = RequestLedger(output / "requests.sqlite3", {"config": config},
                           {"calls": 0, "conservative_cost_usd": 0.0, "billing_unknown": False}, 10, 0.06, create=True)
    backend = DeepSeekProposer(config, request_ledger=ledger)
    seed(output)
    policy = load_policy(ROOT / "configs/case_policy_simulation_v1.json")
    service = CaseService(output / "cases.sqlite3", SimulatedMerchant(output / "merchant.sqlite3"), policy)
    user, staff = Principal("demo", "ext_user"), Principal("demo", "operator", "staff")
    sid = service.new_session(user)["session_id"]
    agent = CaseAgent(service, backend, config["model"], max_calls=5)
    results, error = [], None
    try:
        results.append(agent.turn(user, sid, "订单#EXT001收到的S码衣服发错了，我想换成原来订的S码。请查询订单并建立售后工单。"))
        for c in results[-1]["cases"]:
            value = c["case"]
            image = base64.b64encode(b"\x89PNG\r\n\x1a\nSIMULATED_EVIDENCE").decode()
            value = service.evidence(user, value["case_id"], value["version"], "image/png", image, "模拟附件")
            service.review_evidence(staff, value["case_id"], value["version"], value["evidence"][-1]["evidence_id"], True, "SCRIPTED_STAFF_VERIFICATION_NOT_VISION")
        results.append(agent.turn(user, sid, "我改主意了，不换了，只退S码那件并退回原支付方式，M码那件保留。先展示方案，不要执行。"))
    except Exception as exc:
        error = type(exc).__name__
    finally:
        session = service.session(user, sid)
        cases = [service.get(user, cid) for cid in session["cases"]]
        with service.backend.db.tx() as db:
            operations = service.backend.db.all(db, "operation")
        snapshot = ledger.snapshot()
        summary = {"status": "ERROR" if error else "COMPLETED", "error_type": error, "cases": len(cases),
                   "first_request_created": bool(results and results[0]["cases"]),
                   "latest_return_refund_plan": any(c["state"] == "WAITING_CONFIRMATION" and c["action"] == "return_refund" and c["item_id"] == "ext_item_0" for c in cases),
                   "unconfirmed_business_operations": len(operations), "calls": snapshot["calls"],
                   "conservative_cost_usd": snapshot["conservative_cost_usd"], "billing_unknown": snapshot["billing_unknown"],
                   "vision_verified": False, "real_platform_verified": False, "staff_review": "SCRIPTED_SIMULATION"}
        save(output / "responses.json", results)
        save(output / "session.json", session)
        save(output / "cases.json", cases)
        save(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, args.execute), ensure_ascii=False))


if __name__ == "__main__":
    main()
