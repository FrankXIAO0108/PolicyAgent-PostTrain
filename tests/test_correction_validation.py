from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.training.correction_validation import sha256, validate_correction
from src.training.replay_binding import REPLAY_SCHEMA_VERSION, canonical_json_sha256


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


class CorrectionValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.policy = self.root / "policy.md"
        self.policy.write_text("frozen policy\n", encoding="utf-8")
        self.source = self.root / "source.json"
        self.source_messages = [
            {"role": "user", "content": "Help"},
            {"role": "assistant", "content": "Unsupported claim"},
        ]
        write_json(
            self.source,
            {"simulations": [{"messages": self.source_messages}]},
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def correction(self) -> Path:
        path = self.root / "correction.json"
        write_json(
            path,
            {
                "task_id": "1",
                "author_id": "author",
                "authored_at": "2026-07-28T10:00:00+08:00",
                "generation_mode": "ASSISTANT_TEXT_EDIT",
                "source": {
                    "path": str(self.source),
                    "sha256": sha256(self.source),
                },
                "policy": {
                    "path": str(self.policy),
                    "sha256": sha256(self.policy),
                },
                "system_policy": "frozen policy\n",
                "change_log": [
                    {
                        "category": "FINAL_CLAIM",
                        "reason": "Remove unsupported claim",
                    }
                ],
                "messages": [
                    {"role": "user", "content": "Help"},
                    {"role": "assistant", "content": "Supported answer"},
                ],
            },
        )
        return path

    def approvals(self, correction: Path) -> Path:
        path = self.root / "approvals.jsonl"
        rows = [
            {
                "task_id": "1",
                "correction_sha256": sha256(correction),
                "reviewer_id": reviewer,
                "verdict": "APPROVE",
                "reviewed_at": "2026-07-28T11:00:00+08:00",
                "rationale": "Evidence checked",
                "evidence_files": [str(self.source), str(self.policy)],
            }
            for reviewer in ("reviewer-a", "reviewer-b")
        ]
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_no_correction_fails_closed(self) -> None:
        result = validate_correction(None, None)
        self.assertFalse(result["ready"])

    def test_two_independent_approvals_release_correction(self) -> None:
        correction = self.correction()
        result = validate_correction(correction, self.approvals(correction))
        self.assertTrue(result["ready"])
        self.assertEqual(result["correction_sha256"], sha256(correction))

    def test_missing_approvals_fails_closed(self) -> None:
        result = validate_correction(self.correction(), None)
        self.assertFalse(result["ready"])
        self.assertIn("No independent", result["reasons"][0])

    def test_author_cannot_self_approve(self) -> None:
        correction = self.correction()
        approvals = self.approvals(correction)
        text = approvals.read_text(encoding="utf-8").replace(
            "reviewer-a", "author"
        )
        approvals.write_text(text, encoding="utf-8")
        result = validate_correction(correction, approvals)
        self.assertFalse(result["ready"])
        self.assertTrue(any("author" in reason.lower() for reason in result["reasons"]))

    def test_text_edit_cannot_change_user_observation(self) -> None:
        correction = self.correction()
        payload = json.loads(correction.read_text(encoding="utf-8"))
        payload["messages"][0]["content"] = "Changed user request"
        write_json(correction, payload)
        with self.assertRaisesRegex(ValueError, "preserve all user/tool"):
            validate_correction(correction, None)


class EnvironmentReplayValidationTests(CorrectionValidationTests):
    """SIMULATED receipts; never human approval or a published dataset."""

    def replay_correction(self):
        correction = self.correction()
        source = {
            "id": "SIMULATED-candidate", "task_id": "1",
            "messages": self.source_messages,
        }
        write_json(self.source, {"simulations": [source]})
        payload = json.loads(correction.read_text())
        payload.update({
            "candidate_id": source["id"],
            "generation_mode": "ENVIRONMENT_REPLAY",
            "source": {"path": str(self.source), "sha256": sha256(self.source)},
            "source_provenance": {
                "task_results_path": str(self.source),
                "task_results_sha256": sha256(self.source),
            },
        })
        receipt = {
            "schema_version": REPLAY_SCHEMA_VERSION,
            "candidate_id": source["id"], "task_id": "1",
            "upstream_commit": "a" * 40,
            "source_results_sha256": sha256(self.source),
            "source_simulation_sha256": canonical_json_sha256(source),
            "corrected_messages_sha256": canonical_json_sha256(payload["messages"]),
            "state_preserved": True,
            "original_replay": {"db_match": True, "replay_errors": []},
            "corrected_replay": {"db_match": True, "replay_errors": []},
        }
        return correction, payload, receipt

    def bind_receipt(self, correction, payload, receipt):
        path = self.root / "SIMULATED-replay.json"
        write_json(path, receipt)
        payload["replay_manifest"] = {"path": str(path), "sha256": sha256(path)}
        write_json(correction, payload)

    def test_bound_successful_replay_still_requires_approvals(self):
        path, payload, receipt = self.replay_correction()
        self.bind_receipt(path, payload, receipt)
        result = validate_correction(path, None)
        self.assertEqual(result["reasons"], ["No independent correction approvals supplied."])

    def test_failed_or_wrongly_bound_replay_is_rejected(self):
        for field, value in (
            ("ready", False),
            ("success", False),
            ("task_id", "WRONG_TASK"),
            ("candidate_id", "WRONG_CANDIDATE"),
            ("state_preserved", False),
            ("schema_version", "legacy-unbound"),
            ("source_simulation_sha256", "0" * 64),
            ("source_results_sha256", "0" * 64),
            ("corrected_messages_sha256", "0" * 64),
            ("corrected_replay", {"db_match": False, "replay_errors": []}),
            ("corrected_replay", {"db_match": True, "replay_errors": ["failed"]}),
        ):
            with self.subTest(field=field, value=value):
                path, payload, receipt = self.replay_correction()
                receipt[field] = value
                self.bind_receipt(path, payload, receipt)
                with self.assertRaises(ValueError):
                    validate_correction(path, self.approvals(path))

    def test_changed_messages_cannot_reuse_successful_replay(self):
        path, payload, receipt = self.replay_correction()
        payload["messages"][-1]["content"] = "SIMULATED new unverified answer"
        self.bind_receipt(path, payload, receipt)
        with self.assertRaisesRegex(ValueError, "messages"):
            validate_correction(path, self.approvals(path))

    def test_unbound_failure_receipt_cannot_be_approved(self):
        path, payload, _ = self.replay_correction()
        self.bind_receipt(path, payload, {
            "ready": False, "task_id": "WRONG_TASK", "state_preserved": False,
            "corrected_replay": {"db_match": False, "replay_errors": ["failed"]},
        })
        with self.assertRaises(ValueError):
            validate_correction(path, self.approvals(path))


if __name__ == "__main__":
    unittest.main()
