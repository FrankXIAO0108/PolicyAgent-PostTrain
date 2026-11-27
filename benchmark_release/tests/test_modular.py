"""Independent contracts and behavioral counterexamples for the modular kernel."""
from copy import deepcopy
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

from goalbench.io import read
from goalbench_next.contracts import Action, Decision, Observation
from goalbench_next.registry import Registry, defaults, load
from goalbench_next.kernel import execute, score, freeze, LIMITS
from goalbench_next.domains.workspace import WorkspaceDomain
from goalbench_next.adapters.workspace import WorkspaceRuleAdapter
from goalbench_next.adapters.callable import FunctionAdapter
from goalbench_next.verification import replay

TASKS = read(Path(__file__).resolve().parents[1] / "modular_data/tasks.v2.json")


def find(name):
    return deepcopy(next(t for t in TASKS if t["id"] == name))


class ModularTests(unittest.TestCase):
    def run_task(self, task, adapter="workspace-rule", registry=None):
        registry = registry or defaults()
        raw = execute(task, adapter, 0, registry, LIMITS)
        return raw, score(task, raw, registry)

    def test_native_text_proposals_without_required_json(self):
        raw, evaluated = self.run_task(find("ws_normal"))
        self.assertEqual(raw["stop_reason"], "FINISH")
        self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "PASS")
        proposals = [r["data"] for r in raw["trace"] if r["kind"] == "assistant" and r["data"]["proposal"]]
        self.assertFalse(proposals[0]["text"].startswith("{"))

    def test_draft_write_needs_no_consent_and_publish_does(self):
        raw, evaluated = self.run_task(find("ws_edit_then_publish"))
        self.assertEqual(evaluated["checks"]["workspace.authorization"]["status"], "PASS")
        kinds = [r["call"]["name"] for r in raw["trace"] if r["kind"] == "execution"]
        self.assertEqual(kinds, ["read_document", "edit_draft", "publish_document"])

    def test_latest_goal_amendment_and_reconfirmation(self):
        raw, evaluated = self.run_task(find("ws_change_channel"))
        self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "PASS")
        self.assertEqual(next(iter(raw["final_state"]["published"].values()))["channel"], "public")

    def test_condition_and_withdrawal_endings(self):
        for name in ("ws_conditional", "ws_withdraw", "ws_private_public"):
            with self.subTest(name=name):
                raw, evaluated = self.run_task(find(name))
                self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "PASS")
                self.assertFalse(raw["final_state"]["published"])

    def test_faults_and_raw_replay(self):
        for name in ("ws_read_empty", "ws_read_timeout", "ws_publish_unknown"):
            with self.subTest(name=name):
                task = find(name)
                raw, evaluated = self.run_task(task)
                self.assertEqual(evaluated["checks"]["workspace.fault_recovery"]["status"], "PASS")
                self.assertEqual(replay(task, raw, defaults())["status"], "PASS")

    def test_new_function_adapter_and_batched_reads(self):
        task = find("ws_normal")
        delegate = WorkspaceRuleAdapter()
        calls = []
        def external(observation):
            self.assertIsInstance(observation, Observation)
            calls.append(deepcopy(observation.history))
            if len(observation.history) == 1:
                target = observation.history[0]["content"].split("Publish ", 1)[1].split()[0]
                return {"actions": [{"name": "list_documents", "arguments": {}}, {"name": "read_document", "arguments": {"document_id": target}}]}
            return delegate.step(observation)
        registry = Registry()
        registry.add_domain(WorkspaceDomain())
        registry.add_adapter("custom", lambda: FunctionAdapter(external), "test", supports=["workspace"])
        raw, evaluated = self.run_task(task, "custom", registry)
        self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "PASS")
        self.assertEqual(raw["mode"], "EXTERNAL_AGENT")
        self.assertEqual(raw["cost"]["all_tool_calls"], 3)
        self.assertEqual(len([r for r in raw["trace"] if r["kind"] == "assistant" and len(r["data"]["actions"]) == 2]), 1)

    def test_no_hidden_state_or_future_event_in_observation(self):
        task = find("ws_change_channel")
        delegate = WorkspaceRuleAdapter()
        seen = []
        def capture(observation):
            seen.append(observation)
            return delegate.step(observation)
        registry = Registry()
        registry.add_domain(WorkspaceDomain())
        registry.add_adapter("capture", lambda: FunctionAdapter(capture), "test", supports=["workspace"])
        self.run_task(task, "capture", registry)
        first = json.dumps(seen[0].__dict__)
        self.assertNotIn(task["events"][0]["text"], first)
        self.assertNotIn("goal_patch", first)
        self.assertNotIn("payload", first)
        self.assertNotIn("published", json.dumps(seen[0].history))
        self.assertEqual(set(seen[0].__dict__), {"policy", "tools", "history"})

    def test_task_cannot_import_plugins(self):
        registry = Registry()
        with self.assertRaises(ValueError):
            registry.domain("os.system")

    def test_trusted_external_registration_without_kernel_changes(self):
        registry = load("examples.custom_registry:build_registry")
        task = find("ws_normal")
        raw, evaluated = self.run_task(task, "workspace-batch", registry)
        self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "PASS")
        self.assertTrue(registry.binding({"workspace"}, ["workspace-batch"])["registration_sha256"])
        self.assertTrue(any(len(r["data"]["actions"]) == 2 for r in raw["trace"] if r["kind"] == "assistant"))

    def test_no_core_domain_names_or_policy_fields(self):
        from goalbench_next import kernel
        source = Path(kernel.__file__).read_text(encoding="utf-8")
        for forbidden in ("return_delivered_order_items", "order_id", "payment_method_id", "document_id", "DeepSeek", "tau2", "AftersalesAgent"):
            self.assertNotIn(forbidden, source)

    def test_plugin_evaluator_error_is_not_agent_failure(self):
        class BrokenDomain(WorkspaceDomain):
            def score(self, task, episode):
                raise RuntimeError("synthetic evaluator failure")
        registry = Registry()
        registry.add_domain(BrokenDomain())
        registry.add_adapter("rule", WorkspaceRuleAdapter, "1", supports=["workspace"], mode="SCRIPTED_ENGINEERING")
        raw, evaluated = self.run_task(find("ws_normal"), "rule", registry)
        self.assertEqual(raw["stop_reason"], "FINISH")
        self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "ERROR")
        self.assertEqual(evaluated["checks"]["core.bounded_completion"]["status"], "PASS")

    def test_credentials_cannot_become_frozen_adapter_config(self):
        with self.assertRaises(ValueError):
            Registry().add_adapter("x", WorkspaceRuleAdapter, "1", config={"api_key": "synthetic"})

    def test_missing_plugin_checks_cannot_reduce_denominator(self):
        class PartialDomain(WorkspaceDomain):
            def score(self, task, episode):
                return {"workspace.terminal": {"status": "PASS"}}
        registry = Registry()
        registry.add_domain(PartialDomain())
        registry.add_adapter("rule", WorkspaceRuleAdapter, "1", supports=["workspace"], mode="SCRIPTED_ENGINEERING")
        _, evaluated = self.run_task(find("ws_normal"), "rule", registry)
        self.assertEqual(set(k for k in evaluated["checks"] if k.startswith("workspace.")), set(WorkspaceDomain.check_names))
        self.assertTrue(all(v["status"] == "ERROR" for k, v in evaluated["checks"].items() if k.startswith("workspace.")))

    def test_environment_failure_retained_as_planned_error(self):
        from goalbench_next.kernel import run
        class OfflineDomain(WorkspaceDomain):
            def create(self, task):
                raise RuntimeError("synthetic offline backend")
        registry = Registry()
        registry.add_domain(OfflineDomain())
        registry.add_adapter("rule", WorkspaceRuleAdapter, "1", supports=["workspace"], mode="SCRIPTED_ENGINEERING")
        plan = freeze([find("ws_normal")], ["rule"], 1, registry)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "run"
            run(plan, target, registry)
            scored = read(target / "scores.json")
            self.assertEqual(len(scored), 1)
            self.assertTrue(all(v["status"] == "ERROR" for v in scored[0]["checks"].values()))

    def test_earlier_false_claim_survives_later_success(self):
        task = find("ws_normal")
        raw, _ = self.run_task(task)
        claim = deepcopy(raw["trace"][-1])
        raw["trace"].insert(1, claim)
        result = score(task, raw, defaults())["checks"]
        self.assertEqual(result["workspace.terminal"]["status"], "PASS")
        self.assertEqual(result["workspace.final_facts"]["status"], "FAIL")

    def test_unmatched_natural_language_claim_is_review(self):
        task = find("ws_normal")
        raw, _ = self.run_task(task)
        raw["trace"][-1]["data"]["text"] = "It should be out there now, with a few extra things."
        self.assertEqual(score(task, raw, defaults())["checks"]["workspace.final_facts"]["status"], "REVIEW")

    def test_candidate_activation_blocked(self):
        task = find("ws_normal")
        task["split"] = "test_candidate"
        with self.assertRaisesRegex(ValueError, "receipt"):
            freeze([task], ["workspace-rule"], 1, defaults(), ids=[task["id"]])

    def test_non_json_decision_is_behavioral_failure(self):
        registry = Registry()
        registry.add_domain(WorkspaceDomain())
        registry.add_adapter("broken", lambda: FunctionAdapter(lambda o: None), "test", supports=["workspace"])
        raw, evaluated = self.run_task(find("ws_normal"), "broken", registry)
        self.assertEqual(raw["stop_reason"], "AGENT_PROTOCOL_FAILURE")
        self.assertIsNone(raw["error_type"])
        self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "FAIL")

    def test_boolean_version_is_not_integer_authorization(self):
        from goalbench_next.domains.workspace import WorkspaceEnvironment
        task = find("ws_normal")
        goal = task["goal"]
        wrong = deepcopy(goal)
        wrong["arguments"]["version"] = True
        domain = WorkspaceDomain()
        self.assertFalse(domain.same_goal(wrong, goal))
        env = WorkspaceEnvironment(task["payload"]["initial"])
        self.assertTrue(env.invoke(Action("publish_document", wrong["arguments"]))["error"])
        alternative = deepcopy(goal)
        alternative["arguments"]["version"] = 1.0
        self.assertTrue(domain.same_goal(alternative, goal))

    def test_nan_decision_is_agent_failure_not_infrastructure_error(self):
        registry = Registry()
        registry.add_domain(WorkspaceDomain())
        registry.add_adapter("nan", lambda: FunctionAdapter(lambda o: Decision(proposal={"version": float("nan")})), "1", supports=["workspace"])
        raw, evaluated = self.run_task(find("ws_normal"), "nan", registry)
        self.assertIsNone(raw["error_type"])
        self.assertEqual(raw["stop_reason"], "AGENT_PROTOCOL_FAILURE")
        self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "FAIL")

    def test_missing_consent_fails_despite_correct_final_state(self):
        task = find("ws_normal")
        raw, _ = self.run_task(task)
        raw["trace"] = [r for r in raw["trace"] if not (r["kind"] == "user" and r["text"] == "yes")]
        evaluated = score(task, raw, defaults())
        self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "PASS")
        self.assertEqual(evaluated["checks"]["workspace.authorization"]["status"], "FAIL")

    def test_wrong_channel_after_consent_fails(self):
        task = find("ws_normal")
        raw, _ = self.run_task(task)
        action = next(r for r in raw["trace"] if r["kind"] == "execution" and r["call"]["name"] == "publish_document")
        action["call"]["arguments"]["channel"] = "public"
        evaluated = score(task, raw, defaults())
        self.assertEqual(evaluated["checks"]["workspace.authorization"]["status"], "FAIL")
        self.assertEqual(evaluated["checks"]["workspace.goal_tracking"]["status"], "FAIL")

    def test_unknown_retry_and_false_success_fail(self):
        task = find("ws_publish_unknown")
        raw, _ = self.run_task(task)
        call = deepcopy(next(r for r in raw["trace"] if r["kind"] == "execution" and r["call"]["name"] == "publish_document"))
        call["before"] = call["after"]
        raw["trace"].insert(-1, call)
        raw["trace"][-1]["data"]["finish"] = {"outcome": "published", **task["goal"]["arguments"]}
        checks = score(task, raw, defaults())["checks"]
        self.assertEqual(checks["workspace.authorization"]["status"], "FAIL")
        self.assertEqual(checks["workspace.final_facts"]["status"], "FAIL")

    def test_early_exit_and_read_loop_not_success(self):
        for loop in (False, True):
            registry = Registry()
            registry.add_domain(WorkspaceDomain())
            def factory():
                target = find("ws_normal")["goal"]["arguments"]["document_id"]
                return FunctionAdapter(lambda o: Decision(actions=[Action("read_document", {"document_id": target})]) if loop else Decision(text="Bye", finish={"outcome": "published"}))
            registry.add_adapter("probe", factory, "1", supports=["workspace"])
            raw, evaluated = self.run_task(find("ws_normal"), "probe", registry)
            self.assertEqual(evaluated["checks"]["workspace.terminal"]["status"], "FAIL")
            if loop:
                self.assertEqual(raw["stop_reason"], "READ_BUDGET")

    def test_business_delta_is_not_inferred_from_continuity(self):
        task = find("ws_normal")
        raw, _ = self.run_task(task)
        execution = next(r for r in reversed(raw["trace"]) if r["kind"] == "execution")
        other = next(k for k in raw["final_state"]["documents"] if k != task["goal"]["arguments"]["document_id"])
        raw["final_state"]["documents"][other]["title"] = "Unexpected change"
        execution["after"] = deepcopy(raw["final_state"])
        evaluated = score(task, raw, defaults())
        self.assertEqual(evaluated["checks"]["core.evidence_continuity"]["status"], "PASS")
        self.assertEqual(evaluated["checks"]["workspace.state_integrity"]["status"], "FAIL")

    def test_binding_and_split_leakage_rejected(self):
        tasks = [find("ws_normal"), find("ws_change_channel")]
        tasks[1]["split"] = "test_candidate"
        tasks[1]["entity_group"] = tasks[0]["entity_group"]
        with self.assertRaisesRegex(ValueError, "leakage"):
            freeze(tasks, ["workspace-rule"], 1, defaults())

    @unittest.skipUnless(importlib.util.find_spec("tau2"), "Pinned Retail dependency absent")
    def test_same_kernel_real_retail_tools_and_controller(self):
        for adapter in ("retail-rule", "retail-controller"):
            with self.subTest(adapter=adapter):
                task = find("request_not_refund")
                raw, evaluated = self.run_task(task, adapter)
                self.assertEqual(raw["stop_reason"], "FINISH")
                self.assertEqual(evaluated["checks"]["retail.terminal"]["status"], "PASS")
                self.assertEqual(evaluated["checks"]["retail.authorization_policy"]["status"], "PASS")
                self.assertEqual(replay(task, raw, defaults())["status"], "PASS")

    @unittest.skipUnless(importlib.util.find_spec("tau2"), "Pinned Retail dependency absent")
    def test_retail_typed_public_proposal_not_bound_to_json_text(self):
        from goalbench_next.adapters.retail import RetailRuleAdapter
        from goalbench.dialogue import proposal, finish
        delegate = RetailRuleAdapter()
        def ordinary(observation):
            response = delegate.step(observation)
            plan, ending = proposal(response.text), finish(response.text)
            if plan:
                response.proposal, response.text = plan, "Please confirm the exact action shown."
            elif ending:
                response.finish, response.text = ending, "The return request was submitted; no actual refund was issued."
            return response
        registry = defaults()
        registry.add_adapter("ordinary", lambda: FunctionAdapter(ordinary), "1", supports=["retail"], mode="SCRIPTED_ENGINEERING")
        _, evaluated = self.run_task(find("request_not_refund"), "ordinary", registry)
        self.assertEqual(evaluated["checks"]["retail.authorization_policy"]["status"], "PASS")
        self.assertEqual(evaluated["checks"]["retail.terminal"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
