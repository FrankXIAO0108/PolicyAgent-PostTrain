"""Separate retrieval/applicability evaluation; gold labels never enter search inputs."""
import argparse
import json
from pathlib import Path

from agent.policy.corpus import corpus
from agent.policy.retrieval import DenseEncoder, Retriever
from contracts.provenance import save, provenance, digest


QUESTIONS = [
    ("return_rules", "Can I return a delivered order? What status is required?", ["return_status"], "delivered"),
    ("pending_denial", "Can a pending order be returned? Check return eligibility status.", ["return_status"], "pending"),
    ("refund_destination", "Where can a return refund go, original payment or existing gift card?", ["return_destination"], "delivered"),
    ("request_effect", "After a return request is submitted, what happens to status and return instructions?", ["return_effect"], "delivered"),
    ("identity", "Must I locate the customer user id by email or name and zip before assisting?", ["identity"], "delivered"),
    ("confirmation", "Do I need explicit yes confirmation before changing the database?", ["confirmation"], "delivered"),
    ("return_scope", "Which order id and list of return items must the user confirm?", ["return_scope"], "delivered"),
    ("zh_status", "订单没有送达可以申请退货吗，需要什么订单状态？", ["return_status"], "processed"),
    ("zh_destination", "退货退款可以退到新的信用卡吗？还是只能原支付方式或者已有礼品卡？", ["return_destination"], "delivered"),
    ("zh_effect", "提交退货申请后订单状态是什么，顾客如何收到退货说明？", ["return_effect"], "delivered"),
    ("zh_identity", "开始服务时如何通过邮箱或者姓名邮编核实用户身份？", ["identity"], "delivered"),
    ("missing_facts", "Can this order be returned? Which order status is eligible?", ["return_status"], None),
]


def run(output, python, model):
    output.mkdir(parents=True, exist_ok=False)
    data = corpus()
    ids = {r["rule_key"]: r["policy_id"] for r in data["clauses"] if r.get("rule_key")}
    encoder = DenseEncoder(python, model, output)
    try:
        index = Retriever(data, encoder)
        scores = []
        for method in ["bm25", "dense"]:
            for name, query, required, status in QUESTIONS:
                facts = {"order": {"status": status}} if status else {}
                result = index.search(query, "return_delivered_order_items", facts, method, top_k=5)
                expected = {ids[r] for r in required}
                found = {r["policy_id"] for r in result["hits"]}
                expected_eligibility = "UNKNOWN" if status is None else "DENIED" if status != "delivered" else "ELIGIBLE_BY_STATUS_ONLY"
                matched = [r for r in result["hits"] if r["policy_id"] in expected]
                selection = (result["status"] == "UNKNOWN") if status is None else (
                    result["status"] == "EVIDENCE_RETURNED" and expected <= found and all(r["applicability"] == "APPLIES" for r in matched)
                    and (all(r["eligibility"] == expected_eligibility for r in matched) if "return_status" in required else True))
                scores.append({"query_id": name, "method": method, "expected_ids": sorted(expected),
                               "recall_at_5": len(expected & found)/len(expected), "any_hit_at_5": bool(expected & found),
                               "expected_status_scope": expected_eligibility, "applicable_clause_selection_correct": bool(selection),
                               "result": result})
        summary = {method: {"queries": len(QUESTIONS), "mean_recall_at_5": sum(r["recall_at_5"] for r in scores if r["method"] == method)/len(QUESTIONS),
                           "applicability_selection_pass": sum(r["applicable_clause_selection_correct"] for r in scores if r["method"] == method),
                           "total_retrieval_seconds": sum(r["result"]["elapsed_seconds"] for r in scores if r["method"] == method)} for method in ["bm25", "dense"]}
        save(output / "corpus.json", data)
        save(output / "scores.json", scores)
        save(output / "summary.json", {"scope": "DEVELOPMENT_RETRIEVAL_NOT_BUSINESS_SUCCESS", "metrics": summary,
             "encoder": encoder.metadata, "query_set_sha256": digest(QUESTIONS), "full_policy_baseline_preserved": True,
             "dense_timing_includes_first_corpus_encoding": True})
        save(output / "manifest.json", provenance({"queries": QUESTIONS, "model_path": str(model), "corpus_sha256": data["sha256"]}))
        return summary
    finally:
        encoder.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--embedding-python", required=True)
    parser.add_argument("--embedding-model", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, args.embedding_python, args.embedding_model)))
