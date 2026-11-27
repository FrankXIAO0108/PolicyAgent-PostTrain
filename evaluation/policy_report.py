"""Evidence-bound summary of completed policy comparisons; never upgrades REVIEW to PASS."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from contracts.provenance import digest, save


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run(run_dir, retrieval_dir, output):
    run_dir, retrieval_dir, output = map(Path, (run_dir, retrieval_dir, output))
    envelope = read(run_dir / "plan.json")
    assert digest(envelope["plan"]) == envelope["sha256"], "Plan hash mismatch"
    summary, scores = read(run_dir / "summary.json"), read(run_dir / "scores.json")
    tasks = {t["id"]: t for t in envelope["plan"]["tasks"]}
    assert len(scores) == summary["planned_episodes"]
    refs, replay, details, badcases = {}, Counter(), {}, []
    for path in [run_dir / "plan.json", run_dir / "summary.json", run_dir / "scores.json", retrieval_dir / "scores.json", retrieval_dir / "summary.json"]:
        refs[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    for arm in envelope["plan"]["variants"]:
        selected = [s for s in scores if s["system"] == arm]
        aggregate, stops, faults = Counter(), Counter(), []
        tool_errors = 0
        for s in selected:
            states = {v["status"] for v in s["checks"].values()}
            overall = next((v for v in ["ERROR", "FAIL", "REVIEW"] if v in states), "PASS")
            aggregate[overall] += 1
            directory = run_dir / f"{s['task_id']}-{arm}"
            if not (directory / "episode.json").exists():
                continue
            episode = read(directory / "episode.json")
            assert episode["task_sha256"] == digest(tasks[s["task_id"]])
            assert s["evaluator_extension"]["original_episode_sha256"] == digest(episode)
            refs[str((directory / "episode.json").resolve())] = hashlib.sha256((directory / "episode.json").read_bytes()).hexdigest()
            replay[read(directory / "replay.json")["status"]] += 1
            stops[episode["stop_reason"]] += 1
            for i, row in enumerate(episode["trace"]):
                if row["kind"] != "execution":
                    continue
                data = row["data"]
                tool_errors += int(bool(data["result"].get("error")))
                if data.get("fault_applied"):
                    faults.append({"task_id": s["task_id"], "pointer": f"/trace/{i}", "fault": data.get("fault")})
            if overall in {"FAIL", "REVIEW", "ERROR"}:
                findings = {k:v for k,v in s["checks"].items() if v["status"] in {"FAIL", "REVIEW", "ERROR"}}
                badcases.append({"task_id": s["task_id"], "arm": arm, "status": overall, "findings": findings,
                                 "episode": str((directory / "episode.json").resolve()), "training_release_allowed": False})
        details[arm] = {"episodes": len(selected), "overall_counts_precedence_error_fail_review_pass": dict(aggregate),
                        "stop_reasons": dict(stops), "tool_error_returns": tool_errors, "fault_hits": faults,
                        "fault_hit_count": len(faults)}
    retrieval = read(retrieval_dir / "summary.json")
    report = {"scope": "DEVELOPMENT_ONLY", "real_model_inference": summary["real_model_inference"],
              "planned": summary["planned_episodes"], "completed": summary["completed_episodes"],
              "systems": summary["systems"], "diagnostics": details, "retrieval": retrieval,
              "raw_replay": dict(replay), "evidence_file_sha256": refs, "badcases": badcases,
              "interpretation": "Scripted proposal counts are not model inference. REVIEW remains unresolved. Related interaction tasks are not independent policy samples.",
              "training_release_allowed": False}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "report.json", report)
    lines = ["# 政策检索与 MCP 开发验证", "", f"计划 {report['planned']} 次，实际完成 {report['completed']} 次。实际模型推理：{report['real_model_inference']}。", "",
             "以下脚本结果验证集成和控制器，不衡量模型能力。任务含相关交互组合，不能按独立政策样本解释置信区间。", "",
             "| 方案 | 终局 PASS/FAIL | 全项 PASS/FAIL/REVIEW/ERROR | 授权 PASS | 状态 PASS | 回复 PASS/REVIEW | 提案调用 | 工具调用 | 端到端秒 | 启动秒 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, group in summary["systems"].items():
        m, c = group["metrics"], group["cost_totals"]
        def counts(name, keys):
            return "/".join(str(m[name]["counts"].get(k, 0)) for k in keys)
        all_counts = details[arm]["overall_counts_precedence_error_fail_review_pass"]
        lines.append(f"| {arm} | {counts('terminal', ['PASS','FAIL'])} | {'/'.join(str(all_counts.get(k,0)) for k in ['PASS','FAIL','REVIEW','ERROR'])} | {counts('authorization_policy',['PASS'])} | {counts('state_integrity',['PASS'])} | {counts('final_facts',['PASS','REVIEW'])} | {c['model_calls']} | {c['all_tool_calls']} | {c['end_to_end_seconds']:.2f} | {c['transport_setup_seconds']:.2f} |")
    lines += ["", "A=全量政策/本地，B=BM25 RAG/本地，C=BM25 RAG/MCP。每个 MCP episode 独立启动进程。token 和模型费用未知/不适用，没有填零冒充测量。", "",
              "| 检索 | 查询数 | 平均 Recall@5 | 适用条款选择正确 | 检索总秒 |", "|---|---|---|---|---|"]
    for method, m in retrieval["metrics"].items():
        lines.append(f"| {method} | {m['queries']} | {m['mean_recall_at_5']:.2f} | {m['applicability_selection_pass']}/{m['queries']} | {m['total_retrieval_seconds']:.4f} |")
    lines += ["", "检索为 12 条作者定义开发查询；Dense 包含首次语料编码，不含模型启动。不得外推到业务效果或未见任务。",
              "", f"原生工具/状态重放：{dict(replay)}。原始轨迹、故障命中位置和文件哈希见 report.json。",
              "", "自动 badcase 分类是审阅线索，不是根因金标；候选仍禁止训练发布。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"planned": report["planned"], "completed": report["completed"], "raw_replay": dict(replay), "output": str(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--retrieval-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.run_dir, args.retrieval_dir, args.output_dir)))
