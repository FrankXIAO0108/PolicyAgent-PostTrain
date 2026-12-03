from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

from src.training.teacher_evidence_pack import claim_state_consistency_v2


PROJECT = Path(__file__).resolve().parents[1]
DEVELOPMENT = PROJECT / "data" / "claim_state_v2_development.json"
HOLDOUT = PROJECT / "data" / "claim_state_v2_holdout_v2.json"


def order_record(order):
    record = {"order_id": order["order_id"], "status": order.get("status")}
    if "created_at" in order:
        record["created_at"] = order["created_at"]
    if "payments" in order:
        record["payment_history"] = [
            {"transaction_type": "payment", "amount": amount} for amount in order["payments"]
        ]
    return record


class ClaimStateV2Tests(unittest.TestCase):
    def test_development_suite_is_not_a_holdout_or_training_data(self) -> None:
        dataset = json.loads(DEVELOPMENT.read_text(encoding="utf-8"))
        self.assertFalse(dataset["policy"]["training_allowed"])
        self.assertTrue(dataset["policy"]["rule_tuning_allowed"])
        self.assertEqual(len(dataset["cases"]), 20)

    def test_development_verdicts(self) -> None:
        cases = json.loads(DEVELOPMENT.read_text(encoding="utf-8"))["cases"]
        for case in cases:
            with self.subTest(case=case["case_id"]):
                messages = [
                    {"role": "tool", "content": json.dumps(order_record(order)), "error": False}
                    for order in case.get("tool_orders", [])
                ]
                messages.append({"role": "assistant", "content": case["answer"]})
                orders = {o["order_id"]: order_record(o) for o in case.get("orders", [])}
                result = claim_state_consistency_v2(messages, {"agent": {"orders": orders}})
                self.assertEqual(result["verdict"], case["expected_verdict"])

    def test_frozen_holdout_contract(self) -> None:
        dataset = json.loads(HOLDOUT.read_text(encoding="utf-8"))
        self.assertEqual(dataset["review_status"], "APPROVED_BY_PROJECT_OWNER")
        self.assertEqual(dataset["review"]["reviewer_role"], "project_owner")
        self.assertFalse(dataset["policy"]["training_allowed"])
        self.assertFalse(dataset["policy"]["rule_tuning_allowed"])
        self.assertTrue(dataset["policy"]["evaluation_allowed"])
        cases = dataset["cases"]
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({c["case_id"] for c in cases}), 24)
        self.assertTrue(all(c["owner_review"] == "APPROVED" for c in cases))
        self.assertEqual(Counter(c["expected_verdict"] for c in cases),
                         {"PASS": 6, "FAIL": 6, "REVIEW": 10, "NOT_APPLICABLE": 2})

    def test_v2_keeps_multi_entity_same_span_conservative(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": "Orders #W3000001 and #W3000002 have been cancelled.",
            }
        ]
        final_state = {
            "agent": {
                "orders": {
                    "#W3000001": {
                        "order_id": "#W3000001",
                        "status": "cancelled",
                    },
                    "#W3000002": {
                        "order_id": "#W3000002",
                        "status": "cancelled",
                    },
                }
            }
        }
        result = claim_state_consistency_v2(messages, final_state)
        self.assertEqual(result["verdict"], "REVIEW")
        self.assertEqual(
            result["findings"][0]["reason_code"],
            "MULTIPLE_ORDERS_IN_SINGLE_CLAIM_SPAN",
        )


if __name__ == "__main__":
    unittest.main()
