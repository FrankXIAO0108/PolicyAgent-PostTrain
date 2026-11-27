"""Real tiny causal-LM CPU integration and injected failure paths; no downloads."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

HAS_LM = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "tokenizers", "safetensors"))
if HAS_LM:
    import torch
    from mini_agent_rl.environments.arithmetic import ArithmeticEnvironment
    from mini_agent_rl.llm.controller import run
    from mini_agent_rl.llm.learner import CausalGRPOLearner
    from mini_agent_rl.llm.model import LocalCausalLM, weight_hash
    from mini_agent_rl.llm.rollout import LMRolloutFailure, LMRolloutWorker, TextProtocol
    from mini_agent_rl.observability import Events
    from lm_fixture import config, make_model


@unittest.skipUnless(HAS_LM, "Optional local causal-LM dependencies unavailable")
class LocalLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name)
        self.task = make_model(self.path / "model")
        self.config = config(self.path / "model")
        self.events = Events(self.path / "events.jsonl")
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden"))
        self.network.start()

    def tearDown(self):
        self.network.stop()
        self.temporary.cleanup()

    def backend_and_group(self):
        backend = LocalCausalLM(self.config)
        group = LMRolloutWorker(backend, self.events).collect_group(self.task, "g0", [1, 2, 3, 4])
        return backend, group

    def test_real_sampling_calls_tools_and_preserves_exact_tokens(self):
        backend, group = self.backend_and_group()
        self.assertEqual({row.reward for row in group.trajectories}, {0., 1.})
        for row in group.trajectories:
            self.assertEqual([t.decision.tool for t in row.transitions], ["lookup", "add", "submit"])
            self.assertEqual(sum(row.model_mask), 9)  # Two JSON pieces + genuine EOS per turn.
            self.assertTrue(all(t.decision.token_ids[-1] == 1 for t in row.transitions))
            row.validate()
            with torch.no_grad():
                scored = backend.completion_logprobs(backend.actor, row.prompt_token_ids, row.token_ids)[0]
            observed = torch.tensor(row.behavior_logprobs)
            mask = torch.tensor(row.model_mask, dtype=torch.bool)
            torch.testing.assert_close(scored[mask], observed[mask], atol=1e-4, rtol=0)
        self.assertEqual(next(backend.actor.parameters()).device.type, "cpu")

    def test_causal_shift_matches_prefix_by_prefix_logprobs(self):
        backend, group = self.backend_and_group()
        row = group.trajectories[0]
        with torch.no_grad():
            full = backend.completion_logprobs(backend.actor, row.prompt_token_ids, row.token_ids)[0]
            for index, mask in enumerate(row.model_mask):
                if not mask:
                    continue
                prefix = list(row.prompt_token_ids) + list(row.token_ids[:index])
                logits = backend.actor(input_ids=torch.tensor([prefix]), use_cache=False).logits[0, -1]
                expected = (logits / self.config["temperature"]).log_softmax(-1)[row.token_ids[index]]
                torch.testing.assert_close(full[index], expected, atol=1e-4, rtol=0)

    def test_actual_grpo_updates_parameters_and_keeps_reference_frozen(self):
        backend, group = self.backend_and_group()
        learner = CausalGRPOLearner(backend, self.events)
        result = learner.update(group)
        self.assertTrue(result["parameters_changed"])
        self.assertGreater(result["gradient_norm_before_clip"], 0.)
        self.assertEqual(result["microsteps"], 4)
        self.assertEqual(backend.version, 1)
        self.assertTrue(all(p.grad is None for p in backend.reference.parameters()))
        self.assertEqual(weight_hash(backend.reference), backend.reference_sha256)
        with self.assertRaises(ValueError):
            learner.update(group)

    def test_untrusted_behavior_logprob_cannot_enter_optimizer(self):
        backend, group = self.backend_and_group()
        row = group.trajectories[-1]
        old = list(row.behavior_logprobs)
        old[0] -= .5
        transition = row.transitions[0]
        action = transition.decision
        transition = replace(transition, decision=replace(action, logprobs=(old[0], *action.logprobs[1:])))
        bad = replace(row, behavior_logprobs=tuple(old), transitions=(transition, *row.transitions[1:]))
        before = weight_hash(backend.actor)
        with self.assertRaisesRegex(ValueError, "logprob mismatch"):
            CausalGRPOLearner(backend, self.events).update(replace(group, trajectories=(*group.trajectories[:-1], bad)))
        self.assertEqual(before, weight_hash(backend.actor))
        self.assertEqual(backend.version, 0)
        self.assertTrue(all(p.grad is None for p in backend.actor.parameters()))

    def test_truncation_is_quarantined_not_reward_zero(self):
        backend = LocalCausalLM({**self.config, "max_new_tokens_per_turn": 1})
        with self.assertRaises(LMRolloutFailure) as caught:
            LMRolloutWorker(backend, self.events).collect_group(self.task, "g", [1, 2, 3, 4])
        self.assertEqual(caught.exception.record["reason"], "TOKEN_LIMIT")
        self.assertIsNone(caught.exception.record["reward"])
        self.assertFalse(caught.exception.record["training_eligible"])

    def test_context_and_observation_overflow_are_rejected(self):
        for field, value, reason in (("max_context_tokens", 4, "CONTEXT_LIMIT"),
                                     ("max_completion_tokens", 3, "OBSERVATION_BUDGET")):
            overrides = {"max_new_tokens_per_turn": 3} if field == "max_completion_tokens" else {}
            backend = LocalCausalLM({**self.config, **overrides, field: value})
            with self.assertRaises(LMRolloutFailure) as caught:
                LMRolloutWorker(backend, self.events).collect_group(self.task, "g", [1, 2, 3, 4])
            self.assertEqual(caught.exception.record["reason"], reason)

    def test_infrastructure_exception_is_not_an_invalid_action_reward(self):
        class Broken(ArithmeticEnvironment):
            def step(self, decision):
                raise ValueError("infrastructure failure, not InvalidToolAction")
        backend = LocalCausalLM(self.config)
        with self.assertRaises(LMRolloutFailure) as caught:
            LMRolloutWorker(backend, self.events, Broken).collect_group(self.task, "g", [1, 2, 3, 4])
        self.assertEqual(caught.exception.record["reason"], "ValueError")

    def test_malformed_model_output_is_valid_negative(self):
        backend = LocalCausalLM(self.config)
        # Failure-path injection only; real generation is exercised separately.
        with patch.object(backend, "sample_turn", return_value=([0, 1], [-1., -1.], "EOS")):
            row = LMRolloutWorker(backend, self.events).collect(self.task, backend.snapshot, "g", 0, 1)
        self.assertEqual(row.reward, 0.)
        self.assertEqual(json.loads(row.transitions[-1].result.observation_json)["status"], "INVALID_ACTION")
        self.assertIsNone(TextProtocol.parse('{"tool":"lookup","tool":"submit","arguments":{}}'))
        self.assertIsNone(TextProtocol.parse('{"tool":"submit","arguments":{"answer":true}}'))

    def test_sampling_only_never_updates_or_writes_optimizer_checkpoint(self):
        outcome = run({**self.config, "updates": 1}, self.path / "sample", sample_only=True)
        self.assertEqual(outcome["completed_updates"], 0)
        self.assertEqual(outcome["new_trajectories"], 4)
        self.assertFalse((self.path / "sample/checkpoints").exists())
        self.assertFalse((self.path / "sample/updates.jsonl").exists())

    def test_adam_checkpoint_resume_matches_uninterrupted_run(self):
        full = run(self.config, self.path / "full")
        part = run(self.config, self.path / "part", stop_after=1)
        checkpoint = Path(part["checkpoint"])
        optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)["optimizer"]
        self.assertTrue(optimizer["state"])
        self.assertTrue(all(float(v["step"]) == 1 for v in optimizer["state"].values()))
        resumed = run(self.config, self.path / "resumed", resume=checkpoint)
        self.assertEqual(full["weights_sha256"], resumed["weights_sha256"])
        self.assertEqual(full["policy_sha256"], resumed["policy_sha256"])
        with (checkpoint / "optimizer.pt").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaises(ValueError):
            run(self.config, self.path / "rejected", resume=checkpoint)
        self.assertFalse((self.path / "rejected").exists())

    def test_gpu_and_remote_names_are_rejected(self):
        for cfg in ({**self.config, "device": "cuda"}, {**self.config, "model_path": "remote/not-downloaded"}):
            with self.assertRaises(ValueError):
                run(cfg, self.path / "absent")
            self.assertFalse((self.path / "absent").exists())

    def test_same_version_mutated_weights_cannot_sample(self):
        backend = LocalCausalLM(self.config)
        with torch.no_grad():
            next(backend.actor.parameters()).add_(.001)
        with self.assertRaises(ValueError):
            LMRolloutWorker(backend, self.events).collect_group(self.task, "g", [1, 2, 3, 4])

    def test_failure_preserves_raw_candidate_but_never_calls_optimizer(self):
        bad = {**self.config, "max_new_tokens_per_turn": 1}
        with patch.object(CausalGRPOLearner, "update", side_effect=AssertionError("must not update")) as update:
            with self.assertRaises(LMRolloutFailure):
                run(bad, self.path / "failed")
        update.assert_not_called()
        failure = json.loads((self.path / "failed/failure.json").read_text())
        self.assertEqual(failure["rejected"]["reason"], "TOKEN_LIMIT")
        self.assertTrue(failure["rejected"]["partial_completion_ids"])
        self.assertIn("seed", failure["rejected"])
        self.assertFalse((self.path / "failed/checkpoints").exists())

    def test_cpu_model_loading_never_downloads_or_enables_remote_code(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        with patch.object(AutoTokenizer, "from_pretrained", wraps=AutoTokenizer.from_pretrained) as tokenizer_load:
            with patch.object(AutoModelForCausalLM, "from_pretrained", wraps=AutoModelForCausalLM.from_pretrained) as model_load:
                backend = LocalCausalLM(self.config, training=False)
        for call in (tokenizer_load.call_args, model_load.call_args):
            self.assertTrue(call.kwargs["local_files_only"])
            self.assertFalse(call.kwargs["trust_remote_code"])
        self.assertIsNone(backend.reference)

    def test_tokenizer_mismatch_rejected_before_backward(self):
        backend, group = self.backend_and_group()
        bad = replace(group.trajectories[0], tokenizer_sha256="other")
        with self.assertRaisesRegex(ValueError, "Tokenizer binding"):
            CausalGRPOLearner(backend, self.events).update(replace(group, trajectories=(bad, *group.trajectories[1:])))
        self.assertTrue(all(p.grad is None for p in backend.actor.parameters()))

    def test_microbatch_gradients_equal_full_group_objective(self):
        from mini_agent_rl.torch_learner import grpo_loss
        backend, group = self.backend_and_group()
        rewards = torch.tensor([r.reward for r in group.trajectories])
        advantages = (rewards - rewards.mean()) / (rewards.std(correction=1) + 1e-4)
        new = torch.cat([backend.completion_logprobs(backend.actor, r.prompt_token_ids, r.token_ids)
                         for r in group.trajectories])
        with torch.no_grad():
            ref = torch.cat([backend.completion_logprobs(backend.reference, r.prompt_token_ids, r.token_ids)
                             for r in group.trajectories])
        old = torch.tensor([r.behavior_logprobs for r in group.trajectories])
        mask = torch.tensor([r.model_mask for r in group.trajectories])
        loss = grpo_loss(new, old, ref, advantages, mask,
                         max_completion_tokens=self.config["max_completion_tokens"],
                         epsilon=self.config["clip_epsilon"], beta=self.config["beta"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backend.actor.parameters(), self.config["max_grad_norm"])
        expected = {n: p.grad.clone() for n, p in backend.actor.named_parameters() if p.grad is not None}
        learner = CausalGRPOLearner(backend, self.events)
        captured = {}
        def inspect_step():
            captured.update({n: p.grad.clone() for n, p in backend.actor.named_parameters() if p.grad is not None})
        with patch.object(learner.optimizer, "step", side_effect=inspect_step):
            result = learner.update(group)
        self.assertAlmostEqual(result["loss"], loss.item(), places=6)
        self.assertEqual(set(captured), set(expected))
        for name in expected:
            torch.testing.assert_close(captured[name], expected[name], atol=1e-6, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
