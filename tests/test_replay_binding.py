"""SIMULATED replay receipts for offline evidence checks; no model calls."""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.training.correction_validation import sha256, validate_release_correction
from src.training.replay_binding import (
    SCRIPTED_REPLAY_SCHEMA_VERSION, validate_correction_replay,
)


class ScriptedReplayBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.json"
        self.write(self.source, {"simulations": [{"id": "source-1", "task_id": "1",
            "messages": [{"role": "user", "content": "Please help."}]}]})
        self.messages = [{"role": "user", "content": "Please help."},
                         {"role": "assistant", "content": "Done."}]
        self.spec = self.root / "spec.json"
        self.write(self.spec, {"task_id": "1", "source": {"sha256": sha256(self.source)},
                               "replay": {"seed": 7}})
        self.corrected = self.root / "messages.json"
        self.write(self.corrected, {"task_id": "1", "simulation_id": "new-1", "seed": 7,
                                    "messages": self.messages})
        self.receipt_path = self.root / "replay.json"
        self.receipt = {
            "schema_version": SCRIPTED_REPLAY_SCHEMA_VERSION,
            "status": "COMPLETED", "task_id": "1",
            "source": {"path": str(self.source), "sha256_raw": sha256(self.source)},
            "spec": {"path": str(self.spec), "sha256_raw": sha256(self.spec),
                     "sha256_lf": hashlib.sha256(self.spec.read_text().encode()).hexdigest()},
            "corrected_messages": {"path": str(self.corrected), "sha256": sha256(self.corrected)},
            "replay": {"environment": "tau2-retail", "upstream_commit": "a" * 40, "seed": 7},
            "result": {"success": True, "reward": 1.0, "simulation_id": "new-1",
                       "replay_seed_matches_spec": True},
            "protocol": {"tool_result_pairs_ok": True, "mixed_messages": 0},
            "state": {"corrected_db_match_gold": True, "corrected_state_equals_original": False},
            "prefix_user_mismatches": 0, "tool_result_mismatches": 0,
        }
        self.payload = {"task_id": "1", "messages": self.messages,
                        "source": {"path": str(self.source), "sha256": sha256(self.source)}}

    @staticmethod
    def write(path, payload):
        path.write_text(json.dumps(payload), encoding="utf-8")

    def check(self):
        self.write(self.receipt_path, self.receipt)
        self.payload["replay_manifest"] = {"path": str(self.receipt_path),
                                           "sha256": sha256(self.receipt_path)}
        return validate_correction_replay(self.payload, expected_source_path=self.source)

    def test_completed_regenerated_replay_can_change_original_state(self):
        self.assertEqual(self.check()["task_id"], "1")

    def test_rejects_failure_and_wrong_bindings(self):
        for keys, value in [
            (("result", "success"), False), (("result", "reward"), 0),
            (("result", "simulation_id"), "other"),
            (("source", "sha256_raw"), "0" * 64),
            (("spec", "sha256_lf"), "0" * 64),
            (("corrected_messages", "sha256"), "0" * 64),
            (("protocol", "tool_result_pairs_ok"), False),
            (("state", "corrected_db_match_gold"), False),
            (("state", "replay_errors"), ["failed"]),
            (("tool_result_mismatches",), 1), (("prefix_user_mismatches",), 1),
            (("replay", "seed"), 999),
        ]:
            with self.subTest(keys=keys):
                original = copy.deepcopy(self.receipt)
                target = self.receipt
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                try:
                    with self.assertRaises(ValueError):
                        self.check()
                finally:
                    self.receipt = original

    def test_modified_suffix_cannot_reuse_corrected_message_artifact(self):
        self.payload["messages"] = [*self.messages[:-1], {"role": "assistant", "content": "Changed."}]
        with self.assertRaisesRegex(ValueError, "messages"):
            self.check()

    def test_missing_artifact_returns_value_error(self):
        self.receipt["spec"]["path"] = str(self.root / "missing.json")
        with self.assertRaises(ValueError):
            self.check()

    def use_explicit_local_artifacts(self):
        self.receipt["spec"]["path"] = "/root/remote-run/spec.json"
        self.receipt["corrected_messages"]["path"] = "/root/remote-run/messages.json"
        self.payload["replay_evidence"] = {"local_artifact_paths": {
            "spec_path": str(self.spec), "corrected_messages_path": str(self.corrected),
        }}

    def test_explicit_local_artifacts_accept_returned_remote_receipt(self):
        self.use_explicit_local_artifacts()
        self.assertEqual(self.check()["task_id"], "1")
        frozen = json.loads(self.receipt_path.read_text())
        self.assertEqual(frozen["spec"]["path"], "/root/remote-run/spec.json")
        self.assertEqual(frozen["corrected_messages"]["path"], "/root/remote-run/messages.json")

    def test_local_artifact_override_cannot_replace_bound_content(self):
        self.use_explicit_local_artifacts()
        for path in (self.spec, self.corrected):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                try:
                    self.write(path, {"SIMULATED_wrong_artifact": True})
                    with self.assertRaisesRegex(ValueError, "hash mismatch"):
                        self.check()
                finally:
                    path.write_bytes(original)

    def test_user_prefix_drift_requires_semantic_review(self):
        self.receipt["prefix_user_mismatches"] = 1
        with self.assertRaisesRegex(ValueError, "user prefix differs; semantic review required"):
            self.check()


class ReleaseCorrectionEvidenceTests(unittest.TestCase):
    def test_text_edit_cannot_relabel_source_task_or_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.json"
            messages = [{"role": "user", "content": "Help"},
                        {"role": "assistant", "content": "Old wording"}]
            source.write_text(json.dumps({"simulations": [{
                "task_id": "1", "id": "source-candidate-1", "messages": messages,
            }]}), encoding="utf-8")
            policy = root / "policy.txt"
            policy.write_text("SIMULATED policy", encoding="utf-8")
            correction = root / "correction.json"
            for task_id, candidate_id in (("2", "candidate-2"), ("1", "candidate-2")):
                with self.subTest(task_id=task_id, candidate_id=candidate_id):
                    correction.write_text(json.dumps({
                        "task_id": task_id, "candidate_id": candidate_id,
                        "author_id": "SIMULATED", "authored_at": "2026-10-03T00:00:00+00:00",
                        "generation_mode": "ASSISTANT_TEXT_EDIT",
                        "source": {"path": str(source), "sha256": sha256(source)},
                        "policy": {"path": str(policy), "sha256": sha256(policy)},
                        "system_policy": "SIMULATED policy",
                        "change_log": [{"category": "WORDING", "reason": "SIMULATED"}],
                        "messages": [messages[0], {"role": "assistant", "content": "New wording"}],
                    }), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "source.*(task|candidate)"):
                        validate_release_correction(
                            correction, expected_source_path=source,
                            expected_task_id=task_id, expected_candidate_id=candidate_id,
                        )

    def test_missing_mode_cannot_bypass_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.json"
            source.write_text('{}', encoding="utf-8")
            correction = root / "correction.json"
            correction.write_text(json.dumps({"task_id": "1", "author_id": "SIMULATED",
                "authored_at": "2026-10-03T00:00:00+00:00",
                "source": {"path": str(source), "sha256": sha256(source)},
                "messages": [{"role": "assistant", "content": "Done"}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "generation_mode"):
                validate_release_correction(correction, expected_source_path=source,
                                            expected_task_id="1")

    def test_malformed_payload_returns_value_error(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "malformed.json"
            path.write_text('[]', encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_release_correction(path, expected_source_path=path,
                                            expected_task_id="1")
