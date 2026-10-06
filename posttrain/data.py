"""Bridge runtime evidence to the existing human-review and SFT interfaces."""
import hashlib
import json
from pathlib import Path

from contracts.provenance import save
from src.training.correction_validation import _validate_messages
from src.training.run_teacher_sft import build_chat


def export_candidate(record, source, output):
    if json.loads(Path(source).read_text(encoding="utf-8-sig")) != record:
        raise ValueError("Candidate does not match the immutable source")
    if record.get("inference_mode") == "RECORDED_REPLAY":
        raise ValueError("Replay is regression evidence, not a new training trajectory")
    if record.get("usage_role") != "DEVELOPMENT" or record.get("final_holdout"):
        raise ValueError("Only development evidence can enter this candidate exporter")
    if not record["task_id"].startswith("extension:"):
        raise ValueError("This exporter is scoped to project extension entities")
    _validate_messages(record["messages"])
    messages = []
    for original in record["messages"]:
        m = {k: original[k] for k in ("role", "content", "tool_calls", "id") if k in original}
        m["loss_mask"] = int(m["role"] == "assistant")
        messages.append(m)
    row = {"candidate_id": record["episode_id"], "task_id": record["task_id"],
           "source_path": str(Path(source).resolve()),
           "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
           "source": "developer_authored_fault_probe" if record["model"] == "offline-probe" else "model_extension_run",
           "usage_role": "DEVELOPMENT", "split": None, "status": "PENDING_REVIEW",
           "sft_release_allowed": False, "system_policy": record["system_policy"],
           "group_ids": ["user:ext_user", "order:#EXT001", "product:ext_product"],
           "messages": messages, "tools": record["tools"]}
    # Exercise the actual downstream normalization, not a disconnected sample format.
    chat = build_chat(row)
    save(output, row)
    return {"candidate_path": str(output), "chat_messages": len(chat), "release_allowed": False,
            "assistant_turns": sum(m["role"] == "assistant" for m in chat),
            "next": "Real owner review, corrected replay, entity-disjoint split and existing release gate required"}


def training_preflight(kind, config):
    """Dispatch only offline validation to the existing runners. Never launches training."""
    import subprocess
    import sys
    module, flag = {
        "sft": ("src.training.run_teacher_sft", "--validate-only"),
        "grpo": ("src.training.run_retail_agentic_grpo", "--environment-only-preflight"),
    }[kind]
    return subprocess.call([sys.executable, "-m", module, "--config", str(config), flag])
