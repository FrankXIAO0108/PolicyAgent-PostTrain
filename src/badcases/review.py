"""Case-level review packets and append-only human submissions, not policy gold."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.badcases.presentation import render_case
from src.badcases.schema import CaseReview, CaseState
from src.badcases.store import CaseStore
from contracts.json_io import canonical_json_sha256
from src.verifiers.adjudication import ReviewDecision
from src.verifiers.review_submission import _safe_evidence_path


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def scope_hash(case):
    if case.get("resolved_findings"):
        return canonical_json_sha256({"evidence": case["evidence"], "resolved_findings": case["resolved_findings"]})
    return canonical_json_sha256(case["evidence"])


def _live_sources(case):
    for ref in case["source_locations"]:
        if file_hash(ref["path"]) != ref["sha256"].upper():
            raise ValueError("Original evidence changed; regenerate and resolve source evidence before review")


def _source_context(case):
    evidence = case["evidence"]
    raw = next(ref for ref in evidence["source_refs"] if ref["role"] == "RAW")
    context = {"task_definition": None, "policy": None, "runtime_system_messages": None,
               "source": raw, "visibility": "REVIEWER_ONLY_NOT_AGENT_CONTEXT"}
    if evidence["source_format"] == "tau2":
        payload = json.loads(Path(raw["path"]).read_text(encoding="utf-8-sig"))
        matches = [t for t in payload.get("tasks", []) if str(t.get("id")) == evidence["task_id"]]
        if len(matches) == 1:
            context["task_definition"] = matches[0]
        context["policy"] = payload.get("info", {}).get("environment_info", {}).get("policy")
    elif evidence["source_format"] == "stateful":
        context["runtime_system_messages"] = evidence["raw_record"].get("system_messages")
        # Session records the delivered system prompt under this field, without
        # reconstructing it from current policy files after the run.
        context["runtime_system_prompt"] = evidence["raw_record"].get("system_policy")
    return context


def export_review(store: CaseStore, case_id: str, output_dir: Path):
    case = store.get_case(case_id)
    _live_sources(case)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    packet_id = "review-packet-" + uuid4().hex
    common = {"case_id": case_id, "packet_id": packet_id,
              "expected_revision": case["review_revision"],
              "evidence_binding_sha256": case["evidence_binding_sha256"],
              "review_scope_sha256": scope_hash(case)}
    (output_dir / "case_snapshot.json").write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "trajectory.md").write_text(render_case(case), encoding="utf-8")
    (output_dir / "context.json").write_text(json.dumps(_source_context(case), ensure_ascii=False, indent=2), encoding="utf-8")
    template = {"schema_version": "case-review-v1", **common,
                "actor_type": "HUMAN", "reviewer_id": None, "reviewed_at": None,
                "decision": None, "attributions": [], "step_indices": [],
                "rationale": None, "uncertainties": "", "correct_behavior": "",
                "handling_route": None, "approved_for_correction": None,
                "approved_for_data_release": False}
    (output_dir / "review.json").write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"schema_version": "case-review-packet-v1", **common,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "files": {name: file_hash(output_dir / name) for name in ("case_snapshot.json", "trajectory.md", "context.json")},
                "review_mode": "OWNER_REVIEWED_DEVELOPMENT",
                "training_authorization": False}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "README.md").write_text(
        "# 人工审阅说明\n\n先读 trajectory.md 完整轨迹和 context.json 的任务/Policy；"
        "自动线索只是候选。context.json 是审阅者证据，不代表 Agent 看到的内容。\n\n"
        "把 review.json 另存为 review_completed.json，填写 reviewer_id、带时区 reviewed_at、"
        "decision、attributions、step_indices、rationale、uncertainties、correct_behavior、handling_route。\n\n"
        "decision：CONFIRMED / FALSE_POSITIVE / INSUFFICIENT_EVIDENCE。\n\n"
        "归因可多选：Model / Harness / Tool / Environment / Data / Reward / Evaluation。\n\n"
        "处理方向：CODE_FIX / RULE_FIX / MODEL_CORRECTION / QUARANTINE / NEEDS_MORE_EVIDENCE / CLOSE_NO_ISSUE。\n\n"
        "approved_for_correction 只批准进入模型轨迹修正，不批准训练或发布；未确认问题、"
        "证据不足或来源待核实时填 false。approved_for_data_release 必须保持 false。\n\n"
        "packet_id、case_id、expected_revision 和两个证据哈希不能修改。提交冲突后重新导出，"
        "不要改旧表单版本绕过检查。没有实际人工填写时，不提交此表单。\n",
        encoding="utf-8",
    )
    with closing(store._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        current = store._case_view(db, case_id)
        if current["review_revision"] != case["review_revision"] or scope_hash(current) != common["review_scope_sha256"]:
            raise ValueError("Case changed during export; use a fresh packet")
        db.execute("INSERT INTO review_packets VALUES (?,?,?,?,?,?)", (
            packet_id, case_id, case["review_revision"], common["review_scope_sha256"],
            canonical_json_sha256(manifest), json.dumps(manifest, ensure_ascii=False),
        ))
    return {"packet_id": packet_id, "case_id": case_id,
            "expected_revision": case["review_revision"], "output_dir": str(output_dir)}


def submit_review(store: CaseStore, submission_path: Path, packet_dir: Path, *, expected_revision: int):
    review = CaseReview.model_validate_json(Path(submission_path).read_text(encoding="utf-8-sig"))
    manifest = json.loads((Path(packet_dir) / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("schema_version") != "case-review-packet-v1":
        raise ValueError("Unsupported review packet schema")
    if review.expected_revision != expected_revision:
        raise ValueError("CLI revision does not match submission revision")
    fields = ("case_id", "packet_id", "expected_revision", "evidence_binding_sha256", "review_scope_sha256")
    if any(getattr(review, key) != manifest.get(key) for key in fields):
        raise ValueError("Submission/packet identity binding mismatch")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"case_snapshot.json", "trajectory.md", "context.json"}:
        raise ValueError("Unexpected review evidence files")
    for relative, expected_hash in files.items():
        if file_hash(_safe_evidence_path(Path(packet_dir), relative)) != expected_hash:
            raise ValueError("Review packet evidence hash mismatch")
    # Reuse legacy identity/time/rationale/evidence validation, with a neutral
    # temporary REVIEW label. No policy label or adjudicated gold is persisted.
    ReviewDecision.from_dict({"task_id": "CASE_METADATA", "label": "REVIEW",
                              "reviewer_id": review.reviewer_id, "reviewed_at": review.reviewed_at,
                              "rationale": review.rationale, "evidence_files": list(files)})
    with closing(store._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        packet = db.execute("SELECT * FROM review_packets WHERE packet_id=?", (review.packet_id,)).fetchone()
        if packet is None or packet["manifest_hash"] != canonical_json_sha256(manifest):
            raise ValueError("Packet is unregistered or its manifest changed")
        case = store._case_view(db, review.case_id)
        if case["review_revision"] != review.expected_revision:
            raise ValueError("Review version conflict; export a new packet")
        if scope_hash(case) != review.review_scope_sha256 or case["evidence_binding_sha256"] != review.evidence_binding_sha256:
            raise ValueError("Case evidence changed since the packet was exported")
        _live_sources(case)
        if review.actor_type == "SIMULATED_HUMAN" and not db.execute("SELECT test_mode FROM case_review_meta WHERE singleton=1").fetchone()[0]:
            raise ValueError("Simulated review is allowed only in a test pool")
        if any(i >= len(case["evidence"]["messages"]) for i in review.step_indices):
            raise ValueError("Review references an absent trajectory step")
        if review.decision == "CONFIRMED" and set(review.attributions) & {"Model", "Harness", "Tool"} and not review.step_indices:
            raise ValueError("Confirmed action problem requires specific evidence steps")
        if review.approved_for_correction:
            unresolved = any(f["code"] == "LINEAGE_CONFIG_HASH_MISMATCH" for f in case["evidence"]["findings"])
            if case["evidence"]["usage_role"] == "UNKNOWN" or case["evidence"]["source_split"] == "UNKNOWN" or unresolved:
                raise ValueError("Unresolved source lineage cannot approve trajectory correction")
        state_name = {"CONFIRMED": "CONFIRMED", "FALSE_POSITIVE": "CLOSED_FALSE_POSITIVE",
                      "INSUFFICIENT_EVIDENCE": "EVIDENCE_INSUFFICIENT"}[review.decision]
        if review.approved_for_correction:
            state_name = "AWAITING_CORRECTION"
        revision = case["review_revision"] + 1
        payload = review.model_dump(mode="json")
        state = CaseState(review_state=state_name, review_revision=revision, human_conclusion=payload)
        db.execute("INSERT INTO case_reviews VALUES (?,?,?,?,?)", (
            review.case_id, revision, canonical_json_sha256(payload), json.dumps(payload, ensure_ascii=False),
            datetime.now(timezone.utc).isoformat(),
        ))
        db.execute("UPDATE cases SET state_json=? WHERE case_id=?", (state.model_dump_json(), review.case_id))
    return {"case_id": review.case_id, "revision": revision, "review_state": state_name,
            "training_status": "BLOCKED", "actor_type": review.actor_type}
