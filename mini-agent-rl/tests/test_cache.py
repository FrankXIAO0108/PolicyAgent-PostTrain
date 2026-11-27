"""CPU cache lifecycle and numerical parity; all models are generated locally."""
import importlib.util
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

HAS_LM = all(importlib.util.find_spec(x) is not None for x in ("torch", "transformers", "tokenizers", "safetensors"))
if HAS_LM:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from lm_fixture import config, make_model
    from mini_agent_rl.contracts import canonical, digest
    from mini_agent_rl.controller import source_hashes
    from mini_agent_rl.llm import checkpoint
    from mini_agent_rl.llm.cache import CacheStateError, cache_length
    from mini_agent_rl.llm.config import validate
    from mini_agent_rl.llm.controller import run
    from mini_agent_rl.llm.learner import CausalGRPOLearner
    from mini_agent_rl.llm.model import LocalCausalLM
    from mini_agent_rl.llm.rollout import LMRolloutFailure, LMRolloutWorker, TextProtocol
    from mini_agent_rl.observability import Events


@unittest.skipUnless(HAS_LM, "Optional local causal-LM dependencies unavailable")
class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.task = make_model(self.path / "model")
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden"))
        self.network.start()

    def tearDown(self):
        self.network.stop()
        self.tmp.cleanup()

    def backend(self, mode, **kwargs):
        return LocalCausalLM(config(self.path / "model", cache_mode=mode, **kwargs))

    def prefix(self, backend):
        return TextProtocol(backend.tokenizer).initial(self.task, canonical({"stage": "lookup"}))

    def turn(self, backend, session, prefix, seed=1, sample_id=None):
        return backend.sample_turn(prefix, torch.Generator(device="cpu").manual_seed(seed), budget=64,
                                   session=session, sample_id=sample_id or session.sample_id)

    def collect(self, backend, label):
        events = Events(self.path / f"{label}.jsonl")
        group = LMRolloutWorker(backend, events).collect_group(self.task, "g0", [1, 2, 3, 4])
        counters = [json.loads(line) for line in events.path.read_text().splitlines()
                    if json.loads(line)["event"] == "generation_cache"]
        return group, counters

    def test_modes_are_explicit_and_default_is_unchanged(self):
        validate(config(self.path / "model"))
        for mode in ("none", "turn", "trajectory"):
            validate(config(self.path / "model", cache_mode=mode))
        with self.assertRaises(ValueError):
            validate(config(self.path / "model", cache_mode="auto"))

    def test_actual_tokens_rewards_and_logprobs_match_all_modes(self):
        groups, counters = {}, {}
        for mode in ("none", "turn", "trajectory"):
            backend = self.backend(mode)
            groups[mode], counters[mode] = self.collect(backend, mode)
            self.assertEqual(backend.active_generation_sessions, 0)
            self.assertTrue(all(c["closed"] for c in counters[mode]))
        for mode in ("turn", "trajectory"):
            for reference, actual in zip(groups["none"].trajectories, groups[mode].trajectories, strict=True):
                for key in ("prompt_token_ids", "token_ids", "model_mask", "reward", "stop_reason"):
                    self.assertEqual(getattr(reference, key), getattr(actual, key))
                self.assertLessEqual(max(abs(a - b) for a, b in zip(reference.behavior_logprobs,
                                                                     actual.behavior_logprobs, strict=True)), 1e-4)
        totals = {mode: sum(c["processed_input_tokens"] for c in rows) for mode, rows in counters.items()}
        self.assertGreater(totals["none"], totals["turn"])
        self.assertGreater(totals["turn"], totals["trajectory"])
        self.assertTrue(all(c["cross_turn_reused_tokens"] == 0 for c in counters["turn"]))
        self.assertTrue(all(c["cross_turn_reused_tokens"] > 0 for c in counters["trajectory"]))

    def test_pending_eos_and_tool_suffix_are_forwarded_once_at_correct_positions(self):
        backend = self.backend("trajectory")
        session = backend.new_generation_session("candidate")
        prefix = self.prefix(backend)
        ids, _, stop = self.turn(backend, session, prefix)
        self.assertEqual(stop, "EOS")
        self.assertEqual(ids[-1], backend.eos_ids[0])
        cursor = len(prefix) + len(ids) - 1
        self.assertEqual(cache_length(session.past), cursor)
        self.assertEqual(session.processed, tuple(prefix + ids[:-1]))
        suffix = TextProtocol(backend.tokenizer).observation(canonical({"a": 7, "b": 9, "stage": "add"}))
        frames = []
        original = backend.actor.forward
        def observe(*args, **kwargs):
            frames.append({"ids": kwargs["input_ids"].tolist()[0],
                           "mask": kwargs["attention_mask"].tolist()[0],
                           "position": kwargs["cache_position"].tolist(),
                           "position_ids": kwargs["position_ids"].tolist()[0]})
            return original(*args, **kwargs)
        continued = prefix + ids + suffix
        with patch.object(backend.actor, "forward", side_effect=observe):
            self.turn(backend, session, continued)
        self.assertEqual(frames[0]["ids"], [ids[-1]] + suffix)
        self.assertEqual(frames[0]["mask"], [1] * len(continued))
        self.assertEqual(frames[0]["position"], list(range(cursor, len(continued))))
        self.assertEqual(frames[0]["position_ids"], frames[0]["position"])
        session.close()

    def test_turn_cache_is_freed_after_eos_and_next_turn_prefills(self):
        backend = self.backend("turn")
        session = backend.new_generation_session("candidate")
        prefix = self.prefix(backend)
        ids, _, _ = self.turn(backend, session, prefix)
        self.assertIsNone(session.past)
        self.assertFalse(session.closed)
        suffix = TextProtocol(backend.tokenizer).observation(canonical({"a": 7, "b": 9, "stage": "add"}))
        continued = prefix + ids + suffix
        original = backend.actor.forward
        with patch.object(backend.actor, "forward", wraps=original) as forward:
            self.turn(backend, session, continued)
        first = forward.call_args_list[0].kwargs
        self.assertEqual(first["input_ids"].tolist()[0], continued)
        self.assertIsNone(first["past_key_values"])
        self.assertEqual(session.counts["cross_turn_reused_tokens"], 0)
        session.close()

    def test_two_interleaved_candidates_own_separate_cache_tensors(self):
        backend = self.backend("trajectory")
        a, b = backend.new_generation_session("a"), backend.new_generation_session("b")
        prefix = self.prefix(backend)
        ids_a, _, _ = self.turn(backend, a, prefix)
        self.turn(backend, b, prefix, seed=2)
        self.assertIsNot(a.past, b.past)
        self.assertNotEqual(a.past.layers[0].keys.data_ptr(), b.past.layers[0].keys.data_ptr())
        b_length = cache_length(b.past)
        b_keys = b.past.layers[0].keys.clone()
        suffix = TextProtocol(backend.tokenizer).observation(canonical({"a": 7, "b": 9, "stage": "add"}))
        self.turn(backend, a, prefix + ids_a + suffix)
        self.assertEqual(cache_length(b.past), b_length)
        torch.testing.assert_close(b_keys, b.past.layers[0].keys, rtol=0, atol=0)
        a.close()
        b.close()

    def test_wrong_candidate_or_backend_cannot_borrow_cache(self):
        backend = self.backend("trajectory")
        session = backend.new_generation_session("a")
        prefix = self.prefix(backend)
        with self.assertRaises(CacheStateError):
            self.turn(backend, session, prefix, sample_id="b")
        with self.assertRaises(CacheStateError):
            self.turn(self.backend("trajectory"), session, prefix)
        self.assertFalse(session.closed)
        self.assertIsNone(session.past)
        session.close()

    def test_changed_history_including_uncached_eos_is_rejected_before_rng_draw(self):
        backend = self.backend("trajectory")
        prefix = self.prefix(backend)
        for index in (0, -1):
            session = backend.new_generation_session(f"candidate-{index}")
            ids, _, _ = self.turn(backend, session, prefix)
            changed = prefix + ids
            changed[index] = 0
            rng = torch.Generator(device="cpu").manual_seed(8)
            state = rng.get_state().clone()
            with self.assertRaises(CacheStateError):
                backend.sample_turn(changed, rng, budget=64, session=session, sample_id=session.sample_id)
            self.assertTrue(session.closed)
            self.assertIsNone(session.past)
            torch.testing.assert_close(state, rng.get_state(), atol=0, rtol=0)

    def test_version_and_same_version_parameter_mutation_reject_stale_sessions(self):
        for change in ("version", "parameter"):
            backend = self.backend("trajectory")
            session = backend.new_generation_session("candidate")
            prefix = self.prefix(backend)
            ids, _, _ = self.turn(backend, session, prefix)
            if change == "version":
                backend.version += 1
                backend.snapshot = backend.make_snapshot()
            else:
                with torch.no_grad():
                    next(backend.actor.parameters()).add_(.001)
            with self.assertRaises(CacheStateError):
                self.turn(backend, session, prefix + ids)
            self.assertTrue(session.closed)
            self.assertIsNone(session.past)

    def test_cache_cursor_disagreement_is_rejected(self):
        backend = self.backend("trajectory")
        session = backend.new_generation_session("candidate")
        prefix = self.prefix(backend)
        ids, _, _ = self.turn(backend, session, prefix)
        session.processed += (ids[-1],)  # Pretend pending EOS is already in KV.
        with self.assertRaises(CacheStateError):
            self.turn(backend, session, prefix + ids + [5, 6])
        self.assertTrue(session.closed)

    def test_error_after_cache_mutation_closes_session(self):
        backend = self.backend("trajectory")
        session = backend.new_generation_session("candidate")
        original = backend.actor.forward
        count = 0
        def fail(*args, **kwargs):
            nonlocal count
            value = original(*args, **kwargs)
            count += 1
            if count == 2:
                raise RuntimeError("injected after cache grew")
            return value
        with patch.object(backend.actor, "forward", side_effect=fail):
            with self.assertRaises(RuntimeError):
                self.turn(backend, session, self.prefix(backend))
        self.assertTrue(session.closed)
        self.assertIsNone(session.past)
        self.assertEqual(backend.active_generation_sessions, 0)

    def test_budget_context_and_observation_failures_release_every_cache(self):
        cases = ({"max_new_tokens_per_turn": 1}, {"max_context_tokens": 4},
                 {"max_completion_tokens": 3, "max_new_tokens_per_turn": 3})
        for index, overrides in enumerate(cases):
            backend = self.backend("trajectory", **overrides)
            events = Events(self.path / f"failure-{index}.jsonl")
            with self.assertRaises(LMRolloutFailure):
                LMRolloutWorker(backend, events).collect_group(self.task, "g", [1, 2, 3, 4])
            self.assertEqual(backend.active_generation_sessions, 0)
            cache = [json.loads(x) for x in events.path.read_text().splitlines()
                     if json.loads(x)["event"] == "generation_cache"]
            self.assertEqual(len(cache), 1)
            self.assertTrue(cache[0]["closed"])

    def test_training_invalidates_live_cache_and_uses_uncached_forwards(self):
        backend = self.backend("trajectory")
        group, _ = self.collect(backend, "training")
        held = backend.new_generation_session("held")
        self.turn(backend, held, self.prefix(backend))
        original = backend.actor.forward
        with patch.object(backend.actor, "forward", wraps=original) as forward:
            CausalGRPOLearner(backend, Events(self.path / "learner.jsonl")).update(group)
        self.assertTrue(held.closed)
        self.assertEqual(held.close_reason, "learner_update")
        self.assertIsNone(held.past)
        self.assertTrue(all(call.kwargs["use_cache"] is False for call in forward.call_args_list))
        self.assertTrue(all("past_key_values" not in call.kwargs for call in forward.call_args_list))
        fresh = backend.new_generation_session("fresh")
        self.assertEqual(fresh.processed, ())
        fresh.close()

    def test_checkpoint_restore_invalidates_live_cache(self):
        cfg = config(self.path / "model", cache_mode="trajectory")
        part = run(cfg, self.path / "part", stop_after=1)
        backend = self.backend("trajectory")
        learner = CausalGRPOLearner(backend, Events(self.path / "learner.jsonl"))
        held = backend.new_generation_session("held")
        self.turn(backend, held, self.prefix(backend))
        data = checkpoint.inspect(part["checkpoint"], digest(cfg), source_hashes())
        checkpoint.restore(part["checkpoint"], data, backend, learner)
        self.assertTrue(held.closed)
        self.assertEqual(held.close_reason, "checkpoint_restore")
        self.assertIsNone(held.past)
        self.assertEqual(backend.version, 1)

    def test_cached_resume_matches_continuous_run(self):
        for mode in ("turn", "trajectory"):
            cfg = config(self.path / "model", cache_mode=mode)
            full = run(cfg, self.path / mode / "full")
            part = run(cfg, self.path / mode / "part", stop_after=1)
            resumed = run(cfg, self.path / mode / "resumed", resume=Path(part["checkpoint"]))
            self.assertEqual(full["weights_sha256"], resumed["weights_sha256"])

    def test_rope_model_cached_logits_match_full_prefix_replay(self):
        # Random Qwen2 covers RoPE/cache_position independently of the GPT-2
        # protocol fixture. Teacher-forced prefixes here are not rollout scores.
        path = self.path / "rope"
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=20, hidden_size=32, intermediate_size=64,
                                           num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                           max_position_embeddings=128, attention_dropout=0.,
                                           eos_token_id=1, pad_token_id=2)).eval()
        model.save_pretrained(path, safe_serialization=True)
        self.backend("none").tokenizer.save_pretrained(path)
        backend = LocalCausalLM(config(path, cache_mode="trajectory", max_context_tokens=128))
        session = backend.new_generation_session("rope")
        prefix = [3, 4, 6]
        with torch.inference_mode():
            for suffix in ([7], [1, 5, 12, 6], [8], [1, 5, 13, 6]):
                session.begin_turn(prefix)
                actual = session.next_logits(backend.actor, prefix)
                expected = backend.actor(input_ids=torch.tensor([prefix]), use_cache=False).logits[0, -1]
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                session.end_turn(prefix, "EOS")
                prefix += suffix
        session.close()

    def test_nested_sampling_is_rejected_without_invalidating_owner(self):
        backend = self.backend("trajectory")
        session = backend.new_generation_session("candidate")
        original = backend.actor.forward
        def observe(*args, **kwargs):
            with self.assertRaises(CacheStateError):
                backend.sample_turn(self.prefix(backend), torch.Generator().manual_seed(1), budget=4)
            return original(*args, **kwargs)
        with patch.object(backend.actor, "forward", side_effect=observe):
            self.turn(backend, session, self.prefix(backend))
        self.assertFalse(session.closed)
        session.close()

    def test_grpo_loss_gradients_and_updated_parameters_match_modes(self):
        baseline = None
        for mode in ("none", "turn", "trajectory"):
            backend = self.backend(mode)
            group, _ = self.collect(backend, f"grads-{mode}")
            result = CausalGRPOLearner(backend, Events(self.path / f"loss-{mode}.jsonl")).update(group)
            grads = {name: p.grad.clone() for name, p in backend.actor.named_parameters() if p.grad is not None}
            params = {name: p.detach().clone() for name, p in backend.actor.named_parameters()}
            if baseline is None:
                baseline = result, grads, params
            else:
                self.assertAlmostEqual(result["loss"], baseline[0]["loss"], delta=1e-6)
                for name in grads:
                    torch.testing.assert_close(grads[name], baseline[1][name], atol=1e-6, rtol=1e-4)
                for name in params:
                    torch.testing.assert_close(params[name], baseline[2][name], atol=1e-5, rtol=1e-5)

    def test_standalone_call_does_not_leak_a_trajectory_cache(self):
        backend = self.backend("trajectory")
        backend.sample_turn(self.prefix(backend), torch.Generator().manual_seed(1), budget=64)
        self.assertEqual(backend.active_generation_sessions, 0)

    def test_turn_baseline_matches_transformers_generate_with_cache(self):
        backend = self.backend("turn")
        group, _ = self.collect(backend, "native-reference")
        for row in group.trajectories:
            prefix = list(row.prompt_token_ids)
            # HF generate uses the global CPU RNG; fork it to reproduce the
            # candidate-local Generator without polluting the test process.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(row.seed)
                for transition in row.transitions:
                    inputs = torch.tensor([prefix], dtype=torch.long)
                    output = backend.actor.generate(
                        input_ids=inputs, attention_mask=torch.ones_like(inputs),
                        do_sample=True, temperature=backend.config["temperature"],
                        top_k=0, top_p=1., max_new_tokens=backend.config["max_new_tokens_per_turn"],
                        use_cache=True, eos_token_id=list(backend.eos_ids), pad_token_id=backend.pad_id,
                        return_dict_in_generate=True, output_scores=True)
                    generated = output.sequences[0, len(prefix):].tolist()
                    self.assertEqual(generated, list(transition.decision.token_ids))
                    for token, score, expected in zip(generated, output.scores,
                                                      transition.decision.logprobs, strict=True):
                        self.assertAlmostEqual(score[0].log_softmax(-1)[token].item(), expected, delta=1e-4)
                    prefix += generated + list(transition.result.observation_ids)


if __name__ == "__main__":
    unittest.main()
