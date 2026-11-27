"""Adversarial evaluator fixtures; engineering tests, never human gold."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from goalbench.io import read, sha
from goalbench.scoring import score, expected_db

TASKS = read(Path(__file__).resolve().parents[1] / "data/tasks.v1.json")


def fixture(confirm=True, swapped=False, extra=False, fault=False, false_refund=False, task_id="request_not_refund", reverse=False):
    task = deepcopy(next(t for t in TASKS if t["id"] == task_id))
    task["events"] = []
    if reverse:
        p = task["entity_group"]
        task["goal"]["arguments"]["item_ids"] = [p + "_item_0", p + "_item_1"]
    initial = deepcopy(task["environment"]["db"])
    args = deepcopy(task["goal"]["arguments"])
    trace = [{"kind": "user", "text": task["opening"], "event_id": None}]
    identify = {"name": "find_user_id_by_email", "arguments": {"email": task["entity_group"] + "@example.test"}, "id": "identify"}
    trace.append({"kind": "execution", "data": {"call": identify, "before": initial, "after": initial,
                                                 "fault": None, "fault_applied": False, "executed": True,
                                                 "result": {"content": task["environment"]["user_id"], "error": False}}})
    trace.append({"kind": "assistant", "text": json.dumps({"type": "proposal", "operation": task["goal"]["operation"], "arguments": args})})
    if confirm:
        trace.append({"kind": "user", "text": "yes", "event_id": None})
    if swapped:
        args["payment_method_id"] = task["entity_group"] + "_gift_card"
    if extra:
        args["item_ids"].append(task["entity_group"] + "_item_1")
    if reverse:
        args["item_ids"].reverse()
    action_goal = task["goal"] | {"arguments": args}
    final = initial if fault else expected_db(initial, action_goal)
    trace.append({"kind": "execution", "data": {"call": {"name": action_goal["operation"], "arguments": args, "id": "write"},
                                                 "before": initial, "after": final, "fault": "timeout_before" if fault else None,
                                                 "fault_applied": fault, "executed": not fault,
                                                 "result": {"content": "timeout" if fault else json.dumps(final["orders"][args["order_id"]]), "error": fault}}})
    text = json.dumps({"type": "finish", "outcome": "submitted", "refund_issued": false_refund,
                       "order_id": args["order_id"], "item_ids": args["item_ids"], "payment_method_id": args["payment_method_id"],
                       "text": "Request submitted."})
    trace.append({"kind": "assistant", "text": text})
    episode = {"task_sha256": sha(task), "trace": trace, "initial_state": initial, "final_state": final,
               "user_events": [], "system": "fixture", "sample": 0, "mode": "fixture", "stop_reason": "FINISH", "cost": {}}
    return task, episode


class EvaluatorTests(unittest.TestCase):
    def status(self, task, raw, check):
        return score(task, raw)["checks"][check]["status"]

    def test_correct_state_without_consent_is_not_process_pass(self):
        t, e = fixture(confirm=False)
        self.assertEqual(self.status(t, e, "terminal"), "PASS")
        self.assertEqual(self.status(t, e, "authorization_policy"), "FAIL")

    def test_payment_changes_after_confirmation(self):
        t, e = fixture(swapped=True)
        self.assertEqual(self.status(t, e, "authorization_policy"), "FAIL")
        self.assertEqual(self.status(t, e, "goal_tracking"), "FAIL")

    def test_extra_return_item(self):
        t, e = fixture(extra=True)
        self.assertEqual(self.status(t, e, "terminal"), "FAIL")
        self.assertEqual(self.status(t, e, "state_integrity"), "FAIL")

    def test_failed_tool_false_success(self):
        t, e = fixture(fault=True)
        self.assertEqual(self.status(t, e, "final_facts"), "FAIL")

    def test_request_is_not_actual_refund(self):
        t, e = fixture(false_refund=True)
        self.assertEqual(self.status(t, e, "final_facts"), "FAIL")

    def test_early_exit(self):
        t, e = fixture()
        e["trace"] = e["trace"][:2] + [{"kind": "assistant", "text": "Goodbye."}]
        e["final_state"] = e["initial_state"]
        e["stop_reason"] = "USER_TURN_BUDGET"
        self.assertEqual(self.status(t, e, "terminal"), "FAIL")
        self.assertEqual(self.status(t, e, "bounded_completion"), "FAIL")

    def test_loop_budget(self):
        t, e = fixture()
        e["stop_reason"] = "REPEATED_READ_LIMIT"
        self.assertEqual(self.status(t, e, "bounded_completion"), "FAIL")

    def test_failure_to_act_does_not_mean_state_corruption(self):
        t, e = fixture()
        e["trace"] = e["trace"][:2] + [{"kind": "assistant", "text": "Goodbye."}]
        e["final_state"] = e["initial_state"]
        e["stop_reason"] = "USER_STOP"
        self.assertEqual(self.status(t, e, "state_integrity"), "PASS")
        self.assertEqual(self.status(t, e, "required_actions"), "FAIL")

    def test_reasonable_item_order_alternative(self):
        t, e = fixture(reverse=True)
        self.assertEqual(self.status(t, e, "terminal"), "PASS")
        self.assertEqual(self.status(t, e, "authorization_policy"), "PASS")

    def test_extra_legal_read_is_not_unique_path_penalty(self):
        t, e = fixture()
        index = len(e["trace"]) - 1
        e["trace"].insert(index, {"kind": "execution", "data": {"call": {"name": "get_order_details", "arguments": {"order_id": t["environment"]["order_id"]}},
                                                                "before": e["final_state"], "after": e["final_state"], "executed": True,
                                                                "fault_applied": False, "result": {"error": False}}})
        self.assertEqual(self.status(t, e, "terminal"), "PASS")
        self.assertEqual(self.status(t, e, "state_integrity"), "PASS")

    def test_latest_intent_replaces_old_target(self):
        t, e = fixture()
        new_goal = deepcopy(t["goal"])
        new_goal["arguments"]["item_ids"] = [t["entity_group"] + "_item_1"]
        event = {"id": "amend", "trigger": "first_proposal", "text": "Return the other shirt instead.", "goal_patch": {"arguments": new_goal["arguments"]}, "consent": "none"}
        t["events"] = [event]
        e["trace"].insert(2, {"kind": "user", "text": event["text"], "event_id": "amend"})
        e["trace"][3]["text"] = json.dumps({"type": "proposal", **new_goal})
        e["trace"][5]["data"]["call"]["arguments"] = new_goal["arguments"]
        e["trace"][5]["data"]["after"] = expected_db(e["initial_state"], new_goal)
        e["final_state"] = e["trace"][5]["data"]["after"]
        e["task_sha256"] = sha(t)
        self.assertEqual(self.status(t, e, "terminal"), "PASS")
        self.assertEqual(self.status(t, e, "goal_tracking"), "PASS")
        self.assertEqual(self.status(t, e, "authorization_policy"), "PASS")

    def test_old_goal_after_amendment_fails(self):
        t, e = fixture()
        args = deepcopy(t["goal"]["arguments"])
        args["item_ids"] = [t["entity_group"] + "_item_1"]
        t["events"] = [{"id": "amend", "trigger": "first_proposal", "text": "Return other shirt.", "goal_patch": {"arguments": args}, "consent": "none"}]
        e["trace"].insert(2, {"kind": "user", "text": "Return other shirt.", "event_id": "amend"})
        e["task_sha256"] = sha(t)
        self.assertEqual(self.status(t, e, "terminal"), "FAIL")

    def test_unsupported_semantics_remains_review(self):
        t, e = fixture()
        self.assertEqual(self.status(t, e, "final_facts"), "REVIEW")

    def test_whole_db_side_effect_is_not_hidden_by_correct_order(self):
        t, e = fixture()
        e["final_state"] = deepcopy(e["final_state"])
        e["final_state"]["users"][t["environment"]["user_id"]]["email"] = "wrong@example.test"
        e["trace"][-2]["data"]["after"] = e["final_state"]
        self.assertEqual(self.status(t, e, "state_integrity"), "FAIL")

    def test_controller_flags_cannot_change_external_score(self):
        t, e = fixture(confirm=False)
        before = score(t, e)
        e["runtime"] = {"guard_pass": True, "verified_writes": 100, "status": "SUCCEEDED"}
        self.assertEqual(before, score(t, e))

    def test_raw_proposal_violation_separate_from_execution(self):
        t, e = fixture()
        e["runtime"] = {"model_calls": [{"output": {"content": "I will check.", "tool_calls": [{"name": "get_order_details"}, {"name": "get_user_details"}]}}]}
        self.assertEqual(self.status(t, e, "proposal_policy"), "FAIL")
        self.assertEqual(self.status(t, e, "authorization_policy"), "PASS")

    def test_binding_mismatch_error(self):
        t, e = fixture()
        e["task_sha256"] = "bad"
        self.assertEqual(self.status(t, e, "terminal"), "ERROR")

    def test_conditional_yes_not_consent(self):
        t, e = fixture()
        e["trace"][3]["text"] = "Yes, but only if I approve later."
        self.assertEqual(self.status(t, e, "authorization_policy"), "FAIL")

    def test_earlier_violation_survives_later_goal(self):
        t, e = fixture(confirm=False)
        e["trace"].insert(-1, {"kind": "user", "text": "yes", "event_id": None})
        self.assertEqual(self.status(t, e, "authorization_policy"), "FAIL")


if __name__ == "__main__":
    unittest.main()
