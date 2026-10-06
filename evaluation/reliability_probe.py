"""Offline Task44 prefix diagnostics and real-tool scripted harness probes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from tau2.data_model.message import AssistantMessage as A, UserMessage as U, ToolCall, ToolMessage

from agent.reliability import cheapest_evidence, error_recovery, price_claim
from agent.runtime import Session, ScriptedProposer, action, extension_environment
from agent.write_contract import money
from contracts.provenance import ROOT, provenance, save
from evaluation.historical_diagnostics import file_hash, load, offline


def inspect_prefixes(record):
    """Independent local checks at original prefixes, never stitch a counterfactual episode."""
    products, orders, calls, findings = {}, {}, {}, []
    for index, msg in enumerate(record["messages"]):
        for call in msg.get("tool_calls") or []:
            calls[call["id"]] = call
            if call["name"] == "modify_pending_order_items":
                args = call["arguments"]
                order = orders.get(args["order_id"], {})
                items = {i["item_id"]: i for i in order.get("items", [])}
                for old, new in zip(args["item_ids"], args["new_item_ids"]):
                    item = items.get(old)
                    if not item or item["product_id"] not in products:
                        continue
                    product = products[item["product_id"]]
                    evidence = cheapest_evidence(product)
                    delta = money(product["variants"][new]["price"]) - money(item["price"])
                    findings.append({"message_index": index, "check": "WRITE_PRICE_FACTS",
                                     "unfiltered_minimum": evidence, "selected_item": new,
                                     "selected_is_unfiltered_minimum": new in evidence["item_ids"],
                                     "signed_difference": str(delta),
                                     "effect": "charge" if delta > 0 else "refund" if delta < 0 else "no_change",
                                     "goal_verdict": "REVIEW_USER_SCOPE_NOT_AUTOMATICALLY_BOUND"})
        if msg["role"] == "tool":
            call = calls.get(msg.get("id"))
            if not call:
                continue
            if msg.get("error"):
                recovery = error_recovery(ToolCall.model_validate(call), ToolMessage.model_validate(msg))
                findings.append({"message_index": index, "check": "ERROR_RECOVERY", "recovery": recovery})
            elif call["name"] in {"get_product_details", "get_order_details"}:
                payload = json.loads(msg["content"])
                target, key = (products, "product_id") if call["name"] == "get_product_details" else (orders, "order_id")
                target[payload[key]] = payload
        if msg["role"] == "assistant" and price_claim(msg.get("content")):
            # Exercise the same controller rendering path, with public observed products only.
            session = Session(extension_environment(), task_id="extension:prefix", proposer=lambda **kw: None,
                              reliability_harness=True)
            session.state.products = products.copy()
            original = A.text(msg["content"])
            rendered = session.agent._audit(session.state, "TEXT", original, original)
            findings.append({"message_index": index, "check": "PRICE_CLAIM_REPLACED",
                             "original": msg["content"], "controller_text": rendered.content,
                             "semantic_verdict": "REVIEW"})
    return findings


def scripted_probe(kind, enabled):
    backend = ScriptedProposer()
    env = extension_environment("pending")
    if kind in {"charge", "price_changed"}:
        env.tools.db.products["ext_product"].variants["ext_item_1"].price = 30
    session = Session(env, task_id="extension:" + kind,
                      proposer=backend, reliability_harness=enabled)
    if kind == "empty_turn":
        outputs = iter([A.text(""), A.text("Please provide the order number.")])
        session.backend = lambda **kw: next(outputs)
        reply = session.turn(U.text("Help with my order."))
        checks = {"nonempty_reply": bool(reply.content), "no_write": not session.executions}
    elif kind == "calculator_repair":
        backend.next = action("calculate", expression="min(153.23,135.24)")
        result = session.execute(session.turn(U.text("Compare these prices.")).tool_calls[0])
        result = session.execute(session.turn(result).tool_calls[0])
        backend.next = action("calculate", expression="153.23 - 135.24")
        result = session.execute(session.turn(result).tool_calls[0])
        backend.next = A.text("The numerical difference is 17.99.")
        session.turn(result)
        checks = {"valid_repair_succeeds": not result.error,
                  "duplicate_not_executed": not session.executions[1]["executed"]}
    else:
        for name, args in [("find_user_id_by_email", {"email": "aftersales@example.test"}),
                           ("get_user_details", {"user_id": "ext_user"}),
                           ("get_order_details", {"order_id": "#EXT001"}),
                           ("get_product_details", {"product_id": "ext_product"})]:
            backend.next = action(name, **args)
            result = session.execute(session.turn(U.text("My email is aftersales@example.test.")).tool_calls[0])
            backend.next = A.text("Received.")
            session.turn(result)
        backend.next = action("modify_pending_order_items", order_id="#EXT001", item_ids=["ext_item_0"],
                              new_item_ids=["ext_item_1"], payment_method_id="credit_card_ext")
        session.turn(U.text("Switch to M."))
        call = session.turn(U.text("yes")).tool_calls[0]
        if kind == "price_changed":
            session.env.tools.db.products["ext_product"].variants["ext_item_1"].price = 90
            session.harness_events.append({"decision": "SCRIPTED_ENVIRONMENT_PRICE_CHANGE",
                                           "product_id": "ext_product", "item_id": "ext_item_1",
                                           "old_price": 30, "new_price": 90, "after_confirmation": True})
        result = session.execute(call)
        receipt = session.turn(result)
        checks = ({"write_prevented": not session.executions[-1]["executed"]} if kind == "price_changed" else
                  {"write_verified": session.state.plans[-1].status == "SUCCEEDED",
                   "charge_receipt": "Payment effect: charge" in receipt.content})
    return session.record("SCRIPTED_PROBE_END"), checks


@offline()
def run(config_path, output):
    config = load(config_path)
    if config["scope"] != "TASK44_TRAINING_PREFIX_DIAGNOSTICS_NOT_MODEL_EVALUATION":
        raise ValueError("Only declared training-prefix diagnostics are supported")
    if (config["seed"], config["temperature"], config["max_steps"], config["max_same_read"]) != (300, 0.0, 60, 3):
        raise ValueError("This scripted probe has a fixed sampling and execution protocol")
    if config["scripted_probes"] != ["empty_turn", "calculator_repair", "charge", "price_changed"]:
        raise ValueError("Unexpected scripted probe set")
    source = ROOT / config["source"]
    source_sha = file_hash(source)
    if source_sha != config["source_sha256"]:
        raise ValueError("Original source hash changed")
    records = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if any(str(records[i]["task_id"]) != "44" for i in config["record_indices"]):
        raise ValueError("Unexpected task outside the diagnosed training pool")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "manifest.json", provenance(config) | {"command_argv": sys.argv, "source_sha256": source_sha})
    rows = []
    for index in config["record_indices"]:
        row = {"record_index": index, "findings": inspect_prefixes(records[index]),
               "counterfactual_success": None, "new_model_calls": 0}
        save(output / f"original-{index}.json", row)
        rows.append(row)
    probes = []
    for kind in config["scripted_probes"]:
        for enabled in (False, True):
            record, checks = scripted_probe(kind, enabled)
            save(output / f"{kind}.{enabled}.episode.json", record)
            probes.append({"case": kind, "reliability_harness": enabled, "checks": checks,
                           "scripted_decisions": len(record["model_calls"]), "external_model_calls": 0})
    assert file_hash(source) == source_sha
    summary = {"scope": config["scope"], "historical_records": len(rows), "probes": probes,
               "new_model_calls": 0, "training_release_allowed": False,
               "all_enabled_probe_checks_pass": all(all(p["checks"].values()) for p in probes if p["reliability_harness"])}
    save(output / "summary.json", summary)
    lines = ["# Harness 开发验证", "", "原始轨迹只在各自前缀做局部检查；不拼接干预后的旧回答，不计算反事实成功率。",
             "脚本提案运行真实 Retail 工具；以下不是 Qwen 模型对照成绩。", "",
             "| 用例 | 新 harness | 检查 | 脚本决策调用数 |", "|---|---|---|---|"]
    for p in probes:
        lines.append(f"| {p['case']} | {p['reliability_harness']} | {json.dumps(p['checks'])} | {p['scripted_decisions']} |")
    lines += ["", f"原始训练轨迹前缀：{len(rows)} 条；外部模型调用：0。",
              "", "最便宜目标尚需显式用户绑定；自然语言价格表述仅做窄范围证据替换，语义结论保留 REVIEW。"]
    lines += ["", "| 原始记录 | 局部检查数（不是失败任务数） |", "|---|---|"]
    price_notes = []
    for row in rows:
        counts = dict(Counter(f["check"] for f in row["findings"]))
        lines.append(f"| {row['record_index']} | {json.dumps(counts)} |")
        for finding in row["findings"]:
            if finding["check"] == "WRITE_PRICE_FACTS":
                price_notes.append(f"\n记录 {row['record_index']}，messages[{finding['message_index']}]："
                             f"价格差 {finding['signed_difference']}，方向 {finding['effect']}；"
                             f"无选项筛选的最低价 {finding['unfiltered_minimum']['minimum_price']}。\n")
    lines += price_notes
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    from loguru import logger
    logger.disable("tau2")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reliability_harness_diagnostics_20261005.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.config, args.output_dir)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["all_enabled_probe_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
