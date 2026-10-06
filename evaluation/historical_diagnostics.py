"""Read-only original SFT/GRPO trajectory ingestion and offline Retail diagnostics."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import socket
import statistics
import sys

from contracts.provenance import ROOT, save
from contracts.json_io import canonical_json_sha256


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


@contextmanager
def offline():
    connect, create, address = socket.socket.connect, socket.create_connection, socket.getaddrinfo
    def forbidden(*args, **kwargs):
        raise RuntimeError("Historical diagnostics forbid network calls")
    socket.socket.connect = socket.create_connection = forbidden
    socket.getaddrinfo = forbidden
    try:
        yield
    finally:
        socket.socket.connect, socket.create_connection = connect, create
        socket.getaddrinfo = address


def check_scope(value, label, holdout, task_ids=()):
    from evaluation.evidence_adapter import _assert_working_pool_scope
    _assert_working_pool_scope(value, label)
    if set(map(str, task_ids)) & holdout:
        raise ValueError("Final holdout cannot enter development diagnostics")
    for key in ("claims", "metadata", "config", "source_data"):
        if isinstance(value.get(key), dict):
            check_scope(value[key], label + "." + key, holdout)


def plan_sources(config):
    holdout_path = ROOT / config["holdout_config"]
    holdout = set(map(str, load(holdout_path)["task_ids"]))
    inputs, groups = {str(holdout_path.resolve()): file_hash(holdout_path)}, []
    for spec in config["groups"]:
        root = (ROOT / spec["root"]).resolve()
        manifest_path = root / spec["manifest"]
        manifest = load(manifest_path)
        ids = spec.get("task_ids", manifest.get("task_ids", []))
        check_scope(manifest, "manifest", holdout, ids)
        sources = sorted(root.glob(spec["pattern"])) if spec["format"] == "tau2" else [root / spec["raw"]]
        if not sources:
            raise ValueError("No original source files")
        for path in [manifest_path, *sources, *([root / spec["evidence"], root / spec["config"]] if spec["format"] == "rollout" else [])]:
            inputs[str(path)] = file_hash(path)
        source_config = load(root / spec["config"]) if spec.get("config") else {}
        check_scope(source_config, "source_config", holdout, source_config.get("data", {}).get("task_ids", []))
        if spec["id"] == "task44_training" and manifest.get("optimization_enabled") is not True:
            raise ValueError("Training-sampling group does not match its optimization manifest")
        groups.append({"spec": spec, "root": root, "manifest": manifest, "manifest_path": manifest_path,
                       "config": source_config, "sources": sources, "task_ids": set(map(str, ids))})
    return groups, inputs, holdout


def observations(group, holdout):
    """Stream the large environment sidecar instead of duplicating hundreds of MB."""
    spec = group["spec"]
    if spec["format"] == "tau2":
        count = 0
        seen_tasks = set()
        for path in group["sources"]:
            payload = load(path)
            check_scope(payload, "raw", holdout)
            if len(payload.get("tasks", [])) != 1 or len(payload.get("simulations", [])) != 1:
                raise ValueError("Expected one original simulation per SFT artifact")
            record = payload["simulations"][0]
            task_id = str(record["task_id"])
            check_scope(record, "simulation", holdout, [task_id])
            if task_id not in group["task_ids"] or str(payload["tasks"][0]["id"]) != task_id:
                raise ValueError("SFT task outside its run manifest")
            if task_id in seen_tasks:
                raise ValueError("Duplicate SFT task cannot replace another task")
            seen_tasks.add(task_id)
            yield path, 0, record, payload, None, None
            count += 1
        if count != spec["expected_records"] or seen_tasks != group["task_ids"]:
            raise ValueError("SFT source count changed")
        return
    source = group["sources"][0]
    records = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(records) != spec["expected_records"]:
        raise ValueError("Rollout source count changed")
    needed = defaultdict(list)
    for index, record in enumerate(records):
        task_id = str(record["task_id"])
        check_scope(record, "rollout", holdout, [task_id])
        if task_id not in group["task_ids"]:
            raise ValueError("Rollout task outside configured source group")
        needed[record["evidence_sha256"].upper()].append((index, record))
    matched = set()
    with (group["root"] / spec["evidence"]).open("rb") as stream:
        line_number = 0
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            line_number += 1
            if not line.strip():
                continue
            sidecar = json.loads(line.decode("utf-8-sig"))
            check_scope(sidecar, "environment_sidecar", holdout, [sidecar["task_id"]])
            identity = sidecar["evidence_sha256"].upper()
            if identity not in needed or identity in matched:
                continue
            if canonical_json_sha256({k: v for k, v in sidecar.items() if k != "evidence_sha256"}) != identity:
                raise ValueError("Original environment evidence hash mismatch")
            from evaluation.evidence_adapter import _check_tool_binding
            for index, record in needed[identity]:
                if any(record[k] != sidecar[k] for k in ("task_id", "user_seed", "rollout_stage")):
                    raise ValueError("Raw/evidence task, seed or stage mismatch")
                _check_tool_binding(record["messages"], sidecar)
                yield source, index, record, None, sidecar, {"line": line_number, "byte_offset": offset, "evidence_sha256": identity}
            matched.add(identity)
    if matched != set(needed):
        raise ValueError("Some raw rollouts lack environment evidence")


def audit_case(group, path, index, record, payload, sidecar, locator, inputs):
    from evaluation.historical_replay import diagnose
    from src.evaluation.replay_evaluator import Tau2Runtime, _initialization, replay_task_simulation
    from src.evaluation.db_diff import analyze_db_diff
    from tau2.domains.retail.environment import get_environment
    from tau2.domains.retail.data_model import RetailDB
    env = get_environment()
    reference = None
    if payload is not None:
        runtime = Tau2Runtime()
        data = runtime.Results.model_validate(payload)
        task, simulation = data.tasks[0], data.simulations[0]
        initialization, actions, history = _initialization(task)
        env.set_state(message_history=history, initialization_data=initialization, initialization_actions=actions)
        completion = {"termination_reason": record.get("termination_reason")}
        expected_final = None
        historical = record.get("reward_info") or {}
    else:
        env.tools.db = RetailDB.model_validate(sidecar["initial_state"]["agent"])
        completion, expected_final = record["completion"], sidecar["final_state"]
        historical = record["reward"]
    result = diagnose(record["messages"], completion, env, expected_final)
    if payload is not None:
        rebuilt = replay_task_simulation(task, simulation, constructor=get_environment, domain="retail")
        fatal = [error for error in rebuilt.replay_errors if not error.startswith("gold_action:")]
        warnings = [error for error in rebuilt.replay_errors if error.startswith("gold_action:")]
        reference = {**rebuilt.to_dict(), "valid": not fatal,
                     "reference_action_warnings": warnings,
                     "reference_policy": "PINNED_UPSTREAM_SKIPS_FAILED_GOLD_ACTIONS",
                     "diff": analyze_db_diff(rebuilt.initial_state, rebuilt.agent_state, rebuilt.gold_state).to_dict() if not fatal else None,
                     "interpretation": "Static benchmark reference; disagreement needs latest-user-intent review, not automatic model blame."}
        if warnings:
            result["findings"].append({"code": "REFERENCE_ACTION_WARNING", "certainty": "REVIEW", "step_indices": [],
                                       "detail": "Pinned upstream catches/skips these reference-action errors: " + "; ".join(warnings)})
            result["finding_counts"]["REFERENCE_ACTION_WARNING"] = 1
        if fatal:
            reference["db_match"] = None
            result["findings"].append({"code": "REFERENCE_REPLAY_ERROR", "certainty": "ERROR", "step_indices": [],
                                       "detail": "Static reference replay did not complete"})
            result["finding_counts"]["REFERENCE_REPLAY_ERROR"] = 1
    elif group.get("reference_tasks"):
        task = group["reference_tasks"][str(record["task_id"])]
        identity = (str(record["task_id"]), canonical_json_sha256(sidecar["initial_state"]))
        cache = group.setdefault("reference_cache", {})
        if identity not in cache:
            # Same skip-on-error behavior as the pinned upstream environment evaluator.
            # This reference is evaluation-only and is never used by the Agent preview.
            golden = get_environment(db=RetailDB.model_validate(sidecar["initial_state"]["agent"]))
            warnings = []
            for action in task.evaluation_criteria.actions or []:
                try:
                    golden.make_tool_call(tool_name=action.name, requestor=action.requestor, **action.arguments)
                except Exception as exc:
                    warnings.append({"name": action.name, "error_type": type(exc).__name__})
            cache[identity] = ({"agent": golden.tools.db.model_dump(mode="json")}, warnings)
        golden_state, warnings = cache[identity]
        reference = {"db_match": sidecar["final_state"] == golden_state, "valid": True,
                     "diff": analyze_db_diff(sidecar["initial_state"], sidecar["final_state"], golden_state).to_dict(),
                     "reference_action_warnings": warnings,
                     "reference_policy": "PINNED_UPSTREAM_SKIPS_FAILED_GOLD_ACTIONS",
                     "interpretation": "Static task goal applied to bound initial state; not semantic adjudication of later user intent."}
    metadata = group["manifest"].get("model_run", {})
    reward = historical.get("reward")
    tau = historical.get("tau2") or {}
    db_check = historical.get("db_check") or (tau.get("environment") or {}).get("db_check")
    state_success = db_check.get("db_match") if isinstance(db_check, dict) else None
    if state_success is True and reward == 0:
        result["findings"].append({"code": "STATE_SUCCESS_WITH_ZERO_REWARD", "certainty": "OBSERVED", "step_indices": [],
                                  "detail": f"Recorded DB check passed but scalar reward is zero; termination_basis={historical.get('termination_basis')}; stop={completion.get('stop_reason')}"})
        result["finding_counts"]["STATE_SUCCESS_WITH_ZERO_REWARD"] = 1
    if reference and reference["valid"] and reference["db_match"] is False:
        result["findings"].append({"code": "STATIC_REFERENCE_STATE_REVIEW", "certainty": "REVIEW", "step_indices": [],
                                  "detail": "Final state differs from static task reference; inspect user goal revisions before assigning blame"})
        result["finding_counts"]["STATIC_REFERENCE_STATE_REVIEW"] = 1
    failed_assertions = [a for a in historical.get("nl_assertions") or [] if a.get("met") is False]
    if failed_assertions:
        result["findings"].append({"code": "HISTORICAL_NL_JUDGE_REVIEW", "certainty": "REVIEW", "step_indices": [],
                                  "detail": "Original model judge marked assertions unmet; these are not newly adjudicated facts"})
        result["finding_counts"]["HISTORICAL_NL_JUDGE_REVIEW"] = 1
    result.update(group=group["spec"]["id"], stage=group["spec"]["stage"], task_id=str(record["task_id"]),
                  source_path=str(path), source_sha256=inputs[str(path)], record_index=index,
                  record_sha256=canonical_json_sha256(record), evidence_locator=locator,
                  original_reward=reward, original_reward_is_quality_label=False,
                  original_db_check=db_check, recorded_state_success=state_success,
                  original_nl_assertions=historical.get("nl_assertions"),
                  recorded_action_checks=historical.get("action_checks"),
                  recorded_action_progress=historical.get("action_progress"),
                  original_reward_termination_basis=historical.get("termination_basis"),
                  completion=completion, user_seed=record.get("user_seed"),
                  last_recorded_role=record["messages"][-1].get("role") if record["messages"] else None,
                  model_declared=metadata or group["config"].get("model", {}),
                  reference_comparison=reference,
                  recorded_elapsed_seconds=record.get("elapsed_seconds"),
                  recorded_completion_tokens=completion.get("completion_tokens"),
                  recorded_model_tokens_retained=completion.get("model_tokens_retained"),
                  recorded_observation_tokens_retained=completion.get("observation_tokens_retained"),
                  recorded_customer_turns=record.get("customer_turns"),
                  record_pointer=f"/simulations/{index}" if payload is not None else f"JSONL record {index}",
                  training_release_allowed=False)
    return result


def case_markdown(case, record):
    lines = [f"# {case['case']} · Task {case['task_id']}", "", f"原文件：[{Path(case['source_path']).name}]({Path(case['source_path']).as_posix()})",
             f"记录索引：{case['record_index']}；原Reward：{case.get('original_reward')}；结束原因：{case.get('completion')}", "",
             "以下是诊断线索，最早线索不保证是根因；未审核、未批准训练。", "", "## 线索", ""]
    for finding in case.get("findings", []):
        lines.append(f"- {finding['certainty']} · {finding['code']} · messages {finding['step_indices']}：{finding['detail'][:700]}")
    lines += ["", "## 原始对话与工具位置", ""]
    for index, message in enumerate(record["messages"]):
        view = {k: message[k] for k in ("role", "content", "tool_calls", "id", "error") if k in message}
        if isinstance(view.get("content"), str) and len(view["content"]) > 2400:
            view["content"] = view["content"][:2400] + " … [此展示截断，完整内容见原文件]"
        lines += [f"### messages[{index}]", "", "```json", json.dumps(view, ensure_ascii=False), "```", ""]
    return "\n".join(lines)


def summarize(rows):
    groups = {}
    for name in dict.fromkeys(row["group"] for row in rows):
        selected = [r for r in rows if r["group"] == name]
        counts = Counter(code for r in selected for code in {f["code"] for f in r.get("findings", [])})
        scores = [r["original_reward"] for r in selected if isinstance(r.get("original_reward"), (int, float))]
        groups[name] = {"records": len(selected), "tasks": sorted({r["task_id"] for r in selected}),
                        "official_split_counts": dict(Counter(r.get("official_task_split", "UNKNOWN") for r in selected)),
                        "historical_reward_one": sum(v == 1 for v in scores), "historical_reward_available": len(scores),
                        "historical_reward_mean": statistics.mean(scores) if scores else None,
                        "historical_reward_sample_std": statistics.stdev(scores) if len(scores) > 1 else None,
                        "recorded_db_success": sum(r.get("recorded_state_success") is True for r in selected),
                        "recorded_db_available": sum(type(r.get("recorded_state_success")) is bool for r in selected),
                        "recomputed_reference_matches_recorded_db": sum(type(r.get("recorded_state_success")) is bool and
                            r.get("reference_comparison", {}).get("db_match") == r["recorded_state_success"] for r in selected if r.get("reference_comparison")),
                        "early_eos_last_role": dict(Counter(r.get("last_recorded_role") for r in selected if r.get("completion", {}).get("stop_reason") == "MODEL_EOS_BEFORE_USER_STOP")),
                        "observed_tool_error_events": sum(r.get("finding_counts", {}).get("TOOL_ERROR_DETAIL", 0) for r in selected),
                        "replay_observation_matches": sum(r.get("replay_all_observations_match") is True for r in selected),
                        "replay_errors": sum(bool(r.get("audit_error")) or any(f["certainty"] == "ERROR" for f in r.get("findings", [])) for r in selected),
                        "stop_reasons": dict(Counter(str(r.get("completion", {}).get("stop_reason", r.get("completion", {}).get("termination_reason"))) for r in selected)),
                        "finding_episode_counts": dict(counts),
                        "reward_one_with_observed_tool_error": sum(r.get("original_reward") == 1 and any(f["code"] == "TOOL_ERROR" for f in r.get("findings", [])) for r in selected)}
    comparison = None
    if {"task113_sft", "task113_grpo"} <= groups.keys():
        a, b = groups["task113_sft"], groups["task113_grpo"]
        baseline = a["historical_reward_mean"]
        delta = b["historical_reward_mean"] - baseline if baseline is not None and b["historical_reward_mean"] is not None else None
        comparison = {"scope": "DESCRIPTIVE_HISTORICAL_SAME_TASK_ONLY", "mean_reward_delta": delta,
                      "relative_change": delta / baseline if baseline and delta is not None else None,
                      "generalization_or_causal_claim_allowed": False}
    return {"scope": "HISTORICAL_DEVELOPMENT_DIAGNOSTICS_ONLY", "records": len(rows),
            "status": "HAS_AUDIT_ERRORS" if any(g["replay_errors"] for g in groups.values()) else "COMPLETE",
            "unique_tasks": len({r["task_id"] for r in rows}), "groups": groups,
            "task113_descriptive_comparison": comparison, "model_calls": 0, "training_release_allowed": False}


def write_report(output, rows, summary):
    with (output / "index.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        fields = ["case", "group", "task_id", "record_index", "original_reward", "tool_attempts", "write_attempts", "replay_all_observations_match", "finding_codes", "source_path"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields} | {"finding_codes": ";".join(sorted(row.get("finding_counts", {})))})
    lines = ["# 后训练原始轨迹诊断", "", "离线重放原动作，不生成新模型输出，不干预原动作，不发布训练数据。", "",
             "| 数据组 | 轨迹 | 不同任务 | 原reward=1 | 工具观察完整复现 | 回放/证据错误 |", "|---|---:|---:|---:|---:|---:|"]
    for name, group in summary["groups"].items():
        lines.append(f"| {name} | {group['records']} | {len(group['tasks'])} | {group['historical_reward_one']}/{group['historical_reward_available']} | {group['replay_observation_matches']} | {group['replay_errors']} |")
    lines += ["", "## 已确认的主要现象", ""]
    training = summary["groups"].get("task44_training")
    if training:
        findings = training["finding_episode_counts"]
        lines += [f"1. Task44有{findings.get('EARLY_MODEL_STOP', 0)}条记录为提前EOS；最后记录角色分布为{training['early_eos_last_role']}。这是多轮继续执行/收尾的诊断方向，不能只归为工具参数错误。",
                  f"2. Task44有{findings.get('STATE_SUCCESS_WITH_ZERO_REWARD', 0)}条原DB检查通过但标量Reward为0。原奖励的用户结束条件仍参与计算；这不自动等于Reward误判。",
                  f"3. Task44有{findings.get('REPEATED_FAILED_READ', 0)}条存在相同参数失败后重复调用。逐步记录能定位第一个工具错误及其后未恢复的链条。"]
    lines += ["", "原Reward只按原定义报告，不代表政策合规或回复正确。Task44为训练期采样，不代表最终checkpoint在200个独立任务上的表现。", "",
              "## 诊断覆盖", "", "| 数据组 | 问题/待审线索 | 涉及轨迹数 |", "|---|---|---:|"]
    for name, group in summary["groups"].items():
        for code, count in sorted(group["finding_episode_counts"].items()):
            lines.append(f"| {name} | {code} | {count} |")
    lines += ["", "## 阅读方式", "", "index.csv 可按任务/问题筛选；cases/ 保存逐条诊断和工具步骤；source_path + record_index + message_index 指向不可变原始证据。", "",
              "OBSERVED 是记录中直接可见的现象，不自动等于模型责任；REVIEW 为待核验线索；ERROR 为回放/证据问题，不能计成模型错误。", "",
              "新Agent检查仅对支持的写操作执行只读preview，输入只来自此前记录的公开工具结果。它不是完整Agent反事实执行，也不证明干预后任务能完成。", "",
              "授权沿用现有确认诊断，参数别名/自然语言可能漏检，因此保持REVIEW。静态benchmark参考状态与用户后续改意可能冲突，参考不一致不能直接算模型错误。", "",
              "所有自然语言回复仍需语义审阅。本轮未自动判断意图理解错误，未将first_observed_finding称为已证明根因。", "",
              "## 优先查看的证据", ""]
    if summary["task113_descriptive_comparison"]:
        comparison = summary["task113_descriptive_comparison"]
        lines += [f"Task113两组历史原Reward均值差为{comparison['mean_reward_delta']}，相对变化为{comparison['relative_change']}；仅描述这组小样本，不代表模型整体收益。", ""]
    for code in ("STATE_SUCCESS_WITH_ZERO_REWARD", "NO_EXECUTED_TOOL_BEFORE_EOS", "REPEATED_FAILED_READ", "TOOL_ERROR_DETAIL", "GENERATION_OR_CONTEXT_BUDGET", "SHADOW_PRECONDITION_BLOCK", "AUTHORIZATION_REVIEW", "CURRENT_AGENT_CAPABILITY_GAP", "REFERENCE_ACTION_WARNING", "REPLAY_OBSERVATION_DIVERGED"):
        matches = [r for r in rows if code in r.get("finding_counts", {})]
        for row in matches[:2]:
            finding = next(f for f in row["findings"] if f["code"] == code)
            lines.append(f"- {code}：[case {row['case']}](cases/{row['case']}.md)，task {row['task_id']}，record {row['record_index']}，messages {finding['step_indices']}。{finding['detail'][:230]}")
    lines += ["", "## 后续验证", "", "先人工核对有代表性的错误链和规则误判，再区分需要改模型数据、Agent执行逻辑还是Reward。若Agent干预导致上下文变化，后续必须新推理，不能继续硬接旧轨迹。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@offline()
def run(config_path, output):
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new diagnostic output directory")
    config = load(config_path)
    if config.get("scope") != "HISTORICAL_DEVELOPMENT_DIAGNOSTICS_ONLY":
        raise ValueError("Unsupported diagnostic scope")
    groups, inputs, holdout = plan_sources(config)
    inputs[str(config_path)] = file_hash(config_path)
    output.mkdir(parents=True)
    (output / "cases").mkdir()
    from contracts.provenance import provenance
    from tau2.domains.retail.utils import RETAIL_TASK_SET_PATH, RETAIL_DB_PATH
    from tau2.data_model.tasks import Task
    split_path = RETAIL_TASK_SET_PATH.with_name("split_tasks.json")
    split = load(split_path)
    for path in (RETAIL_TASK_SET_PATH, RETAIL_DB_PATH, split_path):
        inputs[str(path.resolve())] = file_hash(path)
    required_tasks = {task for group in groups if group["spec"]["format"] == "rollout" for task in group["task_ids"]}
    references = {str(task["id"]): Task.model_validate(task) for task in load(RETAIL_TASK_SET_PATH) if str(task["id"]) in required_tasks}
    if set(references) != required_tasks:
        raise ValueError("Original task definitions are missing")
    for group in groups:
        if group["spec"]["format"] == "rollout":
            group["reference_tasks"] = references
    manifest = provenance(config)
    save(output / "manifest.json", manifest | {"inputs_sha256": inputs, "command_argv": sys.argv,
                                               "network_disabled": True, "weights_loaded": False})
    rows = []
    for group in groups:
        for path, index, record, payload, sidecar, locator in observations(group, holdout):
            case = f"{group['spec']['id']}-{len([r for r in rows if r['group'] == group['spec']['id']]):04d}"
            try:
                result = audit_case(group, path, index, record, payload, sidecar, locator, inputs)
            except Exception as exc:
                historical_reward = record.get("reward_info", record.get("reward")) or {}
                result = {"group": group["spec"]["id"], "task_id": str(record["task_id"]), "source_path": str(path),
                          "source_sha256": inputs[str(path)], "record_index": index,
                          "audit_error": type(exc).__name__, "findings": [],
                          "original_reward": historical_reward.get("reward") if isinstance(historical_reward, dict) else None,
                          "completion": record.get("completion") or {"termination_reason": record.get("termination_reason")}}
            result["case"] = case
            result["official_task_split"] = next((name for name in ("train", "test") if str(record["task_id"]) in set(map(str, split[name]))), "UNKNOWN")
            save(output / "cases" / (case + ".json"), result)
            (output / "cases" / (case + ".md")).write_text(case_markdown(result, record), encoding="utf-8")
            rows.append(result)
            if len(rows) % 10 == 0:
                print(json.dumps({"processed": len(rows), "group": group["spec"]["id"]}), flush=True)
    if any(file_hash(path) != expected for path, expected in inputs.items()):
        raise ValueError("Original inputs changed during diagnosis")
    if any(file_hash(path) != expected for path, expected in manifest["sources_sha256"].items()):
        raise ValueError("Diagnostic sources changed during this run")
    summary = summarize(rows)
    summary["original_inputs_unchanged"] = True
    save(output / "summary.json", summary)
    write_report(output, rows, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/historical_diagnostics_20261005_v1.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    with offline():
        from loguru import logger
        logger.disable("tau2")
        result = run(args.config, args.output_dir)
    print(json.dumps({k: result[k] for k in ("records", "unique_tasks", "model_calls")}, indent=2))
    return 0 if result["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
