"""Thin Markdown presentation, with no review or training authorization rules."""
from __future__ import annotations

import json
import re


def fenced(value):
    body = json.dumps(value, ensure_ascii=False, indent=2)
    fence = "`" * max(3, 1 + max((len(run) for run in re.findall(r"`+", body)), default=0))
    return [fence + "json", body, fence, ""]


def render_case(case):
    evidence = case["evidence"]
    lines = [f"# 案例 {case['case_id']}", "",
             f"任务：{evidence['task_id']}；Episode：{evidence['episode_id']}",
             f"审阅：{case['review_state']}；版本：{case['review_revision']}；训练资格：{case['training_status']}",
             f"模型：{evidence['versions'].get('model')}；防护：{evidence['guard_mode']}",
             f"来源用途：{evidence['usage_role']}；原始划分：{evidence['source_split']}", "",
             "自动发现只提供审阅线索，不代替人工判断。", "", "## 自动线索", ""]
    for finding in evidence["findings"]:
        lines.append(f"- {finding['code']}：步骤 {finding['step_indices']}；{finding['detail']}")
    if case.get("resolved_findings"):
        lines += ["", "## 已核实的技术线索（保留原记录）", "", *fenced(case["resolved_findings"])]
    if case["human_conclusion"] is not None:
        lines += ["", "## 最新人工提交", "", *fenced(case["human_conclusion"])]
    else:
        lines += ["", "人工结论为空。", ""]
    lines += ["", "## 完整原始轨迹", ""]
    for index, message in enumerate(evidence["messages"]):
        lines += [f"### 步骤 {index} · {message.get('role', 'UNKNOWN')}", "", *fenced(message)]
    if evidence["controller_events"]:
        lines += ["## 控制器视图", "", *fenced(evidence["controller_events"])]
    lines += ["## 原始证据引用", ""]
    for ref in case["source_locations"]:
        lines.append(f"- {ref['role']}：{ref['path']}；SHA-256：{ref['sha256']}")
    return "\n".join(lines) + "\n"
