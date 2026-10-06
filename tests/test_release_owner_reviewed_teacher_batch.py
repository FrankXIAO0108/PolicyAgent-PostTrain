from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

from src.training.release_owner_reviewed_teacher_batch import (
    HARD_ENTITY_KEYS,
    REPORTED_ENTITY_KEYS,
    assess_batch,
    entity_groups,
)
from src.training.sft_release import sha256
from src.training.replay_binding import canonical_json_sha256


def canonical_hash(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest().upper()


class OwnerReleaseBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.approval_path = self.root / "approval.json"
        self.existing_path = self.root / "existing.jsonl"
        self.holdout_path = self.root / "holdout.json"
        self.correction_path = self.root / "correction.json"
        self.replay_path = self.root / "replay.json"
        source_path = self.root / "source.json"
        superseded_path = self.root / "superseded.json"
        policy_path = self.root / "policy.txt"
        policy_path.write_text("Synthetic unit-test policy", encoding="utf-8")
        self.simulation = {"id": "candidate-44", "task_id": "44", "user_id": "u1",
                           "messages": [{"role": "user", "content": "Cancel my order."}]}
        self.write_json(source_path, {"simulations": [self.simulation]})
        self.write_json(superseded_path, {"old": True})
        self.write_json(self.holdout_path, {"task_ids": ["999"]})
        self.existing = [
            {"candidate_id": "train-old", "task_id": "44", "split": "TRAIN",
             "messages": [{"role": "user", "content": "Existing train."}]},
            {"candidate_id": "validation-old", "task_id": "73", "split": "VALIDATION",
             "messages": [{"role": "tool", "content": '{"user_id":"u2"}'}]},
        ]
        self.existing_path.write_text("\n".join(map(json.dumps, self.existing)), encoding="utf-8")
        self.correction = {
            "candidate_id": "candidate-44", "task_id": "44", "author_id": "author",
            "authored_at": "2026-10-03T10:00:00+08:00", "generation_mode": "ENVIRONMENT_REPLAY",
            "policy": {"path": str(policy_path), "sha256": sha256(policy_path)},
            "system_policy": policy_path.read_text(encoding="utf-8"),
            "change_log": [{"category": "TEST_FIXTURE", "reason": "Synthetic gate test"}],
            "source": {"path": str(source_path), "sha256": sha256(source_path)},
            "supersedes": {"path": str(superseded_path), "sha256": sha256(superseded_path)},
            "source_provenance": {"task_results_path": str(source_path),
                                  "task_results_sha256": sha256(source_path)},
            "messages": [{"role": "user", "content": "Please cancel the order."},
                         {"role": "assistant", "content": "Please confirm cancellation."}],
        }
        self.replay = {
            "schema_version": "tau2-teacher-correction-replay-v2",
            "candidate_id": "candidate-44", "task_id": "44",
            "upstream_commit": "0" * 40,
            "source_results_sha256": sha256(source_path),
            "source_simulation_sha256": canonical_hash(self.simulation),
            "corrected_messages_sha256": canonical_hash(self.correction["messages"]),
            "state_preserved": True,
            "original_replay": {"db_match": True, "replay_errors": []},
            "corrected_replay": {"db_match": True, "replay_errors": []},
        }
        self.approval = {
            "verdict": "APPROVE", "training_release_authorized": True,
            "review_mode": "OWNER_REVIEWED_DEVELOPMENT", "reviewer_id": "owner",
            "split_policy": {"hard_keys": ["task_id", "user_id", "order_id"],
                             "reported_not_hard": ["product_id"]},
            "bindings": {"existing_dataset_sha256": sha256(self.existing_path),
                         "final_holdout_config_sha256": sha256(self.holdout_path)},
        }
        self.bind_files()

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def bind_files(self):
        self.write_json(self.replay_path, self.replay)
        self.correction["replay_manifest"] = {
            "path": str(self.replay_path), "sha256": sha256(self.replay_path)}
        self.write_json(self.correction_path, self.correction)
        self.approval["corrections"] = [{
            "candidate_id": "candidate-44", "task_id": "44",
            "correction_path": str(self.correction_path),
            "correction_sha256": sha256(self.correction_path),
        }]
        self.write_json(self.approval_path, self.approval)

    def assess(self):
        return assess_batch(self.approval_path, self.existing_path, self.holdout_path)

    def test_matching_evidence_releases(self):
        result = self.assess()
        self.assertTrue(result["ready"])
        self.assertEqual(result["counts"]["released"], 1)

    def test_corrected_content_cannot_introduce_validation_entity(self):
        for arguments, result in (({"user_id": "u2"}, '{}'), ({"user_id": "u1"}, '{"user_id":"u2"}')):
            with self.subTest(arguments=arguments):
                self.correction["messages"] = [
                    {"role": "user", "content": "Synthetic lookup."},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "lookup", "name": "get_user_details", "arguments": arguments}]},
                    {"role": "tool", "id": "lookup", "content": result},
                    {"role": "assistant", "content": "Checked."},
                ]
                self.replay["corrected_messages_sha256"] = canonical_hash(self.correction["messages"])
                self.bind_files()
                with self.assertRaisesRegex(ValueError, "hard entity leakage"):
                    self.assess()

    def test_new_entities_are_exported_and_shared_products_are_reported(self):
        self.existing[1]["messages"][0]["content"] = '{"user_id":"u2","product_id":"p-shared"}'
        self.existing_path.write_text("\n".join(map(json.dumps, self.existing)), encoding="utf-8")
        self.approval["bindings"]["existing_dataset_sha256"] = sha256(self.existing_path)
        self.correction["messages"][1:1] = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "q1", "name": "get_user_details", "arguments": {"user_id": "u3"}}]},
            {"role": "tool", "id": "q1", "content": '{"user_id":"u3","order_id":"o3","product_id":"p-shared"}'}]
        self.replay["corrected_messages_sha256"] = canonical_hash(self.correction["messages"])
        self.bind_files()
        result = self.assess()
        self.assertEqual(result["records"][0]["group_ids"], ["order_id:o3", "user_id:u1", "user_id:u3"])
        self.assertEqual(result["records"][0]["reported_product_ids"], ["product_id:p-shared"])
        self.assertEqual(result["audit_rows"][0]["product_overlap_with_validation"], ["product_id:p-shared"])

    def test_replay_of_other_candidate_or_task_is_rejected(self):
        for key, value in (("candidate_id", "other-73"), ("task_id", "73")):
            with self.subTest(key=key):
                original = self.replay[key]
                self.replay[key] = value
                self.bind_files()
                with self.assertRaisesRegex(ValueError, "replay.*binding"):
                    self.assess()
                self.replay[key] = original

    def test_newly_approved_messages_cannot_use_stale_replay(self):
        self.correction["messages"][-1]["content"] = "Cancelled an unrelated order."
        self.bind_files()
        with self.assertRaisesRegex(ValueError, "messages.*hash"):
            self.assess()

    def test_source_simulation_and_results_must_match_replay(self):
        for key in ("source_simulation_sha256", "source_results_sha256"):
            with self.subTest(key=key):
                original = self.replay[key]
                self.replay[key] = "0" * 64
                self.bind_files()
                with self.assertRaisesRegex(ValueError, "source.*hash"):
                    self.assess()
                self.replay[key] = original

    def test_legacy_or_missing_replay_bindings_fail_closed(self):
        self.replay["schema_version"] = "tau2-teacher-correction-replay-v1"
        self.bind_files()
        with self.assertRaisesRegex(ValueError, "replay.*version"):
            self.assess()
        self.replay["schema_version"] = "tau2-teacher-correction-replay-v2"
        del self.replay["corrected_messages_sha256"]
        self.bind_files()
        with self.assertRaisesRegex(ValueError, "messages.*hash"):
            self.assess()

    def test_approved_existing_pool_cannot_lose_validation_rows(self):
        self.existing_path.write_text(json.dumps(self.existing[0]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "existing_dataset.*hash"):
            self.assess()

    def test_holdout_version_must_match_approval(self):
        self.write_json(self.holdout_path, {"task_ids": ["998"]})
        with self.assertRaisesRegex(ValueError, "final_holdout.*hash"):
            self.assess()

    def test_missing_approval_hashes_fail_closed(self):
        self.approval["bindings"] = {}
        self.bind_files()
        with self.assertRaisesRegex(ValueError, "existing_dataset.*hash"):
            self.assess()

    def test_unsuccessful_bound_replay_is_rejected(self):
        self.replay["corrected_replay"]["replay_errors"] = ["unknown order"]
        self.bind_files()
        with self.assertRaisesRegex(ValueError, "replay/state gate"):
            self.assess()

    def test_source_candidate_must_be_unique(self):
        source_path = Path(self.correction["source"]["path"])
        self.write_json(source_path, {"simulations": [self.simulation, self.simulation]})
        self.correction["source"]["sha256"] = sha256(source_path)
        self.bind_files()
        with self.assertRaisesRegex(ValueError, "source candidate/task binding"):
            self.assess()

    def test_binding_preserves_ids_and_error_fields(self):
        messages = [{"role": "tool", "id": "call-1", "content": "ok", "error": False}]
        digest = canonical_json_sha256(messages)
        self.assertEqual(digest, canonical_hash(messages))
        for field, replacement in (("id", "call-2"), ("error", True)):
            with self.subTest(field=field):
                self.assertNotEqual(digest, canonical_json_sha256([{**messages[0], field: replacement}]))

    def test_corrected_message_metadata_cannot_change_after_replay(self):
        self.correction["messages"][-1]["tool_calls"] = [{
            "id": "new-call", "name": "cancel_pending_order", "arguments": {"order_id": "#WRONG"},
        }]
        self.bind_files()
        with self.assertRaisesRegex(ValueError, "messages.*hash"):
            self.assess()


class OwnerReviewedTeacherReleaseTests(unittest.TestCase):
    def test_entities_are_extracted_from_json_tool_content(self) -> None:
        payload = {
            "messages": [
                {
                    "role": "tool",
                    "content": json.dumps(
                        {
                            "user_id": "u1",
                            "order_id": "o1",
                            "product_id": "p1",
                        }
                    ),
                }
            ]
        }
        self.assertEqual(
            entity_groups(payload, HARD_ENTITY_KEYS),
            {"user_id:u1", "order_id:o1"},
        )
        self.assertEqual(
            entity_groups(payload, REPORTED_ENTITY_KEYS),
            {"product_id:p1"},
        )

    def test_product_is_not_a_hard_split_key(self) -> None:
        payload = {"product_id": "p1", "order_id": "o1"}
        self.assertEqual(
            entity_groups(payload, HARD_ENTITY_KEYS), {"order_id:o1"}
        )

    def test_invalid_json_string_is_ignored(self) -> None:
        self.assertEqual(
            entity_groups({"content": "{not-json"}, HARD_ENTITY_KEYS), set()
        )


if __name__ == "__main__":
    unittest.main()
