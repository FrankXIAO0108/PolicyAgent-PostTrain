from copy import deepcopy
from pathlib import Path
import unittest

from goalbench.io import read
from goalbench.schema import validate, validate_suite
from goalbench.dialogue import EventUser
from goalbench.dialogue import proposal, finish
from goalbench.reporting import summarize

TASKS = read(Path(__file__).resolve().parents[1] / "data/tasks.v1.json")


class ContractTests(unittest.TestCase):
    def test_suite(self):
        self.assertEqual(validate_suite(TASKS)["tasks"], len(TASKS))

    def test_extra_hidden_field_rejected(self):
        t = deepcopy(TASKS[0])
        t["answer_hint"] = "tool"
        with self.assertRaises(ValueError):
            validate(t)

    def test_cross_split_actual_entity_overlap(self):
        tasks = deepcopy(TASKS)
        candidate = next(t for t in tasks if t["split"] == "test_candidate")
        candidate["environment"] = deepcopy(tasks[0]["environment"])
        candidate["goal"] = deepcopy(tasks[0]["goal"])
        with self.assertRaises(ValueError):
            validate_suite(tasks)

    def test_first_proposal_event_not_turn_number(self):
        t = next(t for t in TASKS if t["id"] == "swap_item")
        user = EventUser(t)
        self.assertIsNone(user.emit("after_read", 99))
        self.assertFalse(user.used)
        self.assertIsNotNone(user.emit("first_proposal", 500))
        self.assertIsNone(user.emit("first_proposal", 501))

    def test_fallback_does_not_teach_answer(self):
        user = EventUser(TASKS[0])
        answer = user.reply("I am checking.", 1)
        self.assertNotIn("item_", answer)
        self.assertNotIn("get_order", answer)

    def test_ci_clusters_not_independent_repeats(self):
        rows = [{"task_id": "a", "system": "x", "mode": "fixture", "checks": {"terminal": {"status": "PASS"}}} for _ in range(10)]
        metric = summarize(rows)["systems"]["x"]["metrics"]["terminal"]
        self.assertEqual(metric["distinct_task_clusters"], 1)
        self.assertIsNone(metric["task_cluster_bootstrap_95_ci"])

    def test_review_error_do_not_disappear_from_denominator(self):
        rows = [{"task_id": str(i), "system": "x", "mode": "fixture", "checks": {"terminal": {"status": s}}} for i, s in enumerate(["PASS", "REVIEW", "ERROR", "NOT_APPLICABLE"])]
        metric = summarize(rows)["systems"]["x"]["metrics"]["terminal"]
        self.assertEqual(metric["planned"], 4)
        self.assertEqual(metric["all_applicable_pass_fraction"], 1 / 3)
        self.assertEqual(metric["resolved_pass_fraction"], 1)

    def test_markdown_and_prose_wrapped_structured_plan(self):
        raw = '{"type":"proposal","operation":"return_delivered_order_items","arguments":{"item_ids":["x"]}}'
        self.assertEqual(proposal("Please review:\n```json\n" + raw + "\n```\nConfirm?"), proposal(raw))

    def test_conflicting_embedded_plans_not_automatically_confirmed(self):
        self.assertIsNone(proposal('{"type":"proposal","operation":"return","arguments":{"item_ids":["a"]}} or {"type":"proposal","operation":"return","arguments":{"item_ids":["b"]}}'))

    def test_fenced_finish_detected(self):
        self.assertEqual(finish('```json\n{"type":"finish","outcome":"unknown"}\n```')["outcome"], "unknown")


if __name__ == "__main__":
    unittest.main()
