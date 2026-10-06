"""Synthetic receipts for release-gate unit tests, never human approval or replay evidence."""
from __future__ import annotations

import json
from pathlib import Path

from src.training.replay_binding import REPLAY_SCHEMA_VERSION, canonical_json_sha256
from src.training.sft_release import sha256


def bind_test_replay(correction_path: Path, source_path: Path, task_id: str, candidate_id: str):
    correction = json.loads(correction_path.read_text(encoding="utf-8"))
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source.setdefault("simulations", [{"messages": []}])
    source["simulations"][0].update(id=candidate_id, task_id=task_id)
    source_path.write_text(json.dumps(source), encoding="utf-8")
    policy_path = correction_path.with_suffix(".policy.txt")
    policy_path.write_text(correction.get("system_policy", ""), encoding="utf-8")
    replay_path = correction_path.with_suffix(".replay.json")
    replay = {
        "scope": "SIMULATED_UNIT_TEST_ONLY",
        "schema_version": REPLAY_SCHEMA_VERSION,
        "candidate_id": candidate_id, "task_id": task_id,
        "upstream_commit": "0" * 40,
        "source_results_sha256": sha256(source_path),
        "source_simulation_sha256": canonical_json_sha256(source["simulations"][0]),
        "corrected_messages_sha256": canonical_json_sha256(correction["messages"]),
        "state_preserved": True,
        "original_replay": {"db_match": True, "replay_errors": []},
        "corrected_replay": {"db_match": True, "replay_errors": []},
    }
    replay_path.write_text(json.dumps(replay), encoding="utf-8")
    correction.update(
        candidate_id=candidate_id, task_id=task_id,
        author_id="SIMULATED_CORRECTION_AUTHOR",
        authored_at="2026-10-03T10:00:00+08:00",
        generation_mode="ENVIRONMENT_REPLAY",
        source={"path": str(source_path), "sha256": sha256(source_path)},
        source_provenance={"task_results_path": str(source_path), "task_results_sha256": sha256(source_path)},
        policy={"path": str(policy_path), "sha256": sha256(policy_path)},
        system_policy=policy_path.read_text(encoding="utf-8"),
        change_log=[{"category": "TEST_FIXTURE", "reason": "Simulated correction for gate regression"}],
        replay_manifest={"path": str(replay_path), "sha256": sha256(replay_path)},
    )
    correction_path.write_text(json.dumps(correction), encoding="utf-8")
    return replay_path
