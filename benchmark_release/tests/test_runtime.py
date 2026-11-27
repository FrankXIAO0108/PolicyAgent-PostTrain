from pathlib import Path
import importlib.util
import json
import unittest
import tempfile

from goalbench.io import read


@unittest.skipUnless(importlib.util.find_spec("tau2"), "Pinned tau2 runtime not installed")
class RuntimeTests(unittest.TestCase):
    def test_paid_free_vertical_chain(self):
        from goalbench.runner import episode, LIMITS
        from goalbench.adapters import PublicRuleProposer
        from goalbench.scoring import score
        tasks = read(Path(__file__).resolve().parents[1] / "data/tasks.v1.json")
        task = next(t for t in tasks if t["id"] == "request_not_refund")
        for variant in ("baseline", "controlled"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                raw = episode(task, variant, 0, PublicRuleProposer(), "probe", Path(tmp), "scripted", LIMITS)
                self.assertEqual(score(task, raw)["checks"]["terminal"]["status"], "PASS")
                self.assertEqual(score(task, raw)["checks"]["authorization_policy"]["status"], "PASS")

    def test_agent_context_does_not_contain_hidden_task(self):
        from goalbench.runner import episode, LIMITS
        from goalbench.adapters import PublicRuleProposer
        tasks = read(Path(__file__).resolve().parents[1] / "data/tasks.v1.json")
        task = next(t for t in tasks if t["id"] == "swap_item")
        with tempfile.TemporaryDirectory() as tmp:
            raw = episode(task, "controlled", 0, PublicRuleProposer(), "probe", Path(tmp), "scripted", LIMITS)
            first = json.dumps(raw["runtime"]["model_calls"][0]["messages"])
            self.assertNotIn("goal_patch", first)
            self.assertNotIn("expected", first)
            self.assertNotIn("Actually return only", first)
            self.assertNotIn(task["id"], first)

    def test_candidate_comparison_rejected(self):
        from goalbench.runner import freeze
        tasks = read(Path(__file__).resolve().parents[1] / "data/tasks.v1.json")
        with self.assertRaisesRegex(ValueError, "candidates"):
            freeze(tasks, ["candidate_0"], ["baseline"], 1, None)

    def test_raw_tool_replay_independent_of_controller(self):
        from goalbench.runner import episode, LIMITS
        from goalbench.adapters import PublicRuleProposer
        from goalbench.verification import verify_replay
        tasks = read(Path(__file__).resolve().parents[1] / "data/tasks.v1.json")
        task = next(t for t in tasks if t["id"] == "write_unknown_after")
        with tempfile.TemporaryDirectory() as tmp:
            raw = episode(task, "controlled", 0, PublicRuleProposer(), "probe", Path(tmp), "scripted", LIMITS)
            self.assertEqual(verify_replay(task, raw)["status"], "PASS")
            raw["final_state"]["orders"][task["environment"]["order_id"]]["status"] = "delivered"
            with self.assertRaises(ValueError):
                verify_replay(task, raw)

    def test_empty_model_turn_is_behavioral_failure(self):
        from goalbench.runner import episode, LIMITS
        from goalbench.scoring import score
        from goalbench._vendor.agent.local_backend import EmptyModelResponse
        tasks = read(Path(__file__).resolve().parents[1] / "data/tasks.v1.json")
        task = next(t for t in tasks if t["id"] == "request_not_refund")
        def empty(**kwargs):
            raise EmptyModelResponse("synthetic empty generation")
        with tempfile.TemporaryDirectory() as tmp:
            raw = episode(task, "baseline", 0, empty, "probe", Path(tmp), "scripted", LIMITS)
            self.assertIsNone(raw["error_type"])
            self.assertEqual(raw["model_error_type"], "EmptyModelResponse")
            self.assertEqual(score(task, raw)["checks"]["terminal"]["status"], "FAIL")
