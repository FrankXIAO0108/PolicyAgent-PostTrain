"""Pending-review export for recorded RAG model requests with dynamic public memory."""
from copy import deepcopy
import json
from pathlib import Path
import hashlib
import sqlite3

from contracts.provenance import digest, save
from posttrain.decisions import _audit_map, _blocked_reasons, _target_problems, _validate_history, _without_raw_data, _origin


def export(episode_path, plan_path, output):
    episode_path, plan_path, output = Path(episode_path), Path(plan_path), Path(output)
    episode = json.loads(episode_path.read_text(encoding="utf-8"))
    envelope = json.loads(plan_path.read_text(encoding="utf-8"))
    if digest(envelope["plan"]) != envelope["sha256"]:
        raise ValueError("Plan hash mismatch")
    if envelope["plan"].get("scope") != "POLICY_RAG_DEVELOPMENT_COMPARISON":
        raise ValueError("Unsupported plan scope")
    task = next(t for t in envelope["plan"]["tasks"] if t["id"] == episode["task_id"])
    if task["split"] != "dev" or episode.get("mode") != "api":
        raise ValueError("Only genuine API development records; never scripted or frozen-test data")
    if episode["task_sha256"] != digest(task):
        raise ValueError("Task/episode binding mismatch")
    from contracts.request_ledger import RequestLedger
    ledger_path = plan_path.parent / "requests.sqlite3"
    billing = RequestLedger.read_snapshot(ledger_path)
    if billing["binding_sha256"] != digest({"plan_sha256": envelope["sha256"]}) or billing["billing_unknown"]:
        raise ValueError("Ledger does not bind this completed known-billing run")
    with sqlite3.connect(ledger_path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        requests = {r[0]: {"request": json.loads(r[1]), "receipt": json.loads(r[2]) if r[2] else None, "state": r[3]}
                    for r in connection.execute("SELECT request_id,request_json,receipt_json,state FROM requests")}
    record = episode["runtime"]
    audits = _audit_map(record)
    output.mkdir(parents=True, exist_ok=False)
    runtime_path = output / "runtime_source.json"
    save(runtime_path, record)
    runtime_sha = hashlib.sha256(runtime_path.read_bytes()).hexdigest()
    rows = []
    refs = [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in [episode_path, plan_path, ledger_path]]
    previous = -1
    for i,call in enumerate(record["model_calls"]):
        messages, tools = call["messages"], call["tools"]
        if not messages or messages[0]["role"] != "system" or any(m["role"] == "system" for m in messages[1:]):
            raise ValueError("Exactly one captured system prefix is required")
        history, raw = messages[1:], call.get("output")
        if len(history) <= previous or [_without_raw_data(m) for m in history] != [_without_raw_data(m) for m in record["messages"][:len(history)]]:
            raise ValueError("Actual history differs from the public conversation prefix")
        previous = len(history)
        _validate_history(history)
        if tools != record["tools"] or call["model"] != record["model"] or call["sampling"] != record["sampling"]:
            raise ValueError("Model/tool/sampling drift")
        receipt = call.get("backend_receipt", {})
        if receipt.get("backend") != "deepseek_api" or not receipt.get("durable_request_id"):
            raise ValueError("Native provider receipt and durable request binding required")
        durable = requests.get(receipt["durable_request_id"])
        if not durable or durable["state"] != "SETTLED" or durable["request"] != receipt.get("request") or durable["receipt"].get("response") != receipt.get("response"):
            raise ValueError("Model call differs from its durable request/response evidence")
        from tau2.data_model.message import SystemMessage, UserMessage, AssistantMessage, ToolMessage
        from agent.local_backend import chat_messages
        types = {"system": SystemMessage, "user": UserMessage, "assistant": AssistantMessage, "tool": ToolMessage}
        wire = chat_messages([types[m["role"]].model_validate(m) for m in messages])
        for m in wire:
            for c in m.get("tool_calls", []):
                c["function"]["arguments"] = json.dumps(c["function"]["arguments"], ensure_ascii=False)
        if wire != receipt.get("request", {}).get("messages"):
            raise ValueError("Captured dynamic memory prefix differs from actual provider request")
        ei, event = audits.get(len(history), (None, {}))
        if raw and event and _without_raw_data(raw) != _without_raw_data(event.get("raw_model_proposal", {})):
            raise ValueError("Model output differs from controller audit")
        problems = _blocked_reasons(call) or _target_problems(raw, tools)
        status = "NEEDS_CORRECTION" if problems else "PENDING_REVIEW"
        if not event:
            status, problems = "BLOCKED", ["MISSING_CONTROLLER_EVENT"]
        hashes = {"input_sha256": digest(messages), "output_sha256": digest(raw), "tools_sha256": digest(tools)}
        entry = {"model_call_index": i, "status": status, "reasons": problems, "event_index": ei, **hashes}
        if status == "PENDING_REVIEW":
            sample = {"schema_version": "aftersales-model-decision-v1", "candidate_id": f"{record['episode_id']}:{i}",
                      "task_id": "extension:" + task["id"], "episode_id": record["episode_id"],
                      "source_split": "UNKNOWN", "original_split": "dev", "usage_role": "DEVELOPMENT", "split": None,
                      "status": status, "sft_release_allowed": False, "training_release_allowed": False,
                      "system_policy": messages[0]["content"], "system_policy_mode": "CAPTURED_PUBLIC_MEMORY_PREFIX",
                      "messages": [deepcopy(m) | {"loss_mask": 0, "origin": _origin(j,m,audits)} for j,m in enumerate(history)] + [deepcopy(raw) | {"loss_mask": 1, "origin": "MODEL"}],
                      "raw_model_output": raw, "tools": tools, "model": call["model"], "sampling": call["sampling"],
                      "tool_arguments_format": "object", "source_refs": refs, "source_path": str(runtime_path.resolve()),
                      "source_sha256": runtime_sha, "model_call_index": i, "input_sha256": digest(messages),
                      "output_sha256": digest(raw), "tools_sha256": digest(tools),
                      "representation": "MODEL_PROPOSAL_NOT_EXECUTED_ACTION",
                      "group_ids": ["episode:"+record["episode_id"], *[f"{singular}:{entity}" for plural,singular in [("users","user"),("orders","order"),("products","product")] for entity in record["initial_state"][plural]]],
                      "host_intervention": {"decision": event.get("decision"), "text_proposal_converted": event.get("text_proposal_converted", False)}}
            name = f"{i}.decision.json"
            save(output / name, sample)
            entry["sample_path"] = name
            entry["sample_sha256"] = hashlib.sha256((output / name).read_bytes()).hexdigest()
        rows.append(entry)
    result = {"schema_version": "aftersales-decision-index-v1", "source_refs": refs, "decisions": rows,
              "source_path": str(runtime_path.resolve()), "source_sha256": runtime_sha, "model_call_count": len(record["model_calls"]),
              "task_id": "extension:" + task["id"], "episode_id": record["episode_id"], "source_split": "UNKNOWN", "original_split": "dev",
              "usage_role": "DEVELOPMENT", "split": None,
              "status": "PENDING_REVIEW", "training_release_allowed": False, "sft_release_allowed": False,
              "pending_count": sum(r["status"] == "PENDING_REVIEW" for r in rows)}
    save(output / "index.json", result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.episode, args.plan, args.output_dir)))
