"""CPU-only tests of CUDA opt-in, metadata inspection and event plumbing."""
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from mini_agent_rl.llm.config import authorize_device, validate
from mini_agent_rl.llm.preflight import inspect_local
from mini_agent_rl.llm.profiling import DeviceProfiler


def metadata_fixture(root):
    (root / "config.json").write_text(json.dumps({"model_type": "gpt2", "n_positions": 256}), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    raw = json.dumps({"weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 24)
    return {"backend": "hf_causal_lm", "model_path": str(root), "device": "cpu", "seed": 7,
            "updates": 2, "group_size": 4, "max_steps": 3, "max_new_tokens_per_turn": 4,
            "max_completion_tokens": 64, "max_context_tokens": 256, "temperature": .8,
            "learning_rate": 1e-6, "beta": .02, "clip_epsilon": .2, "max_grad_norm": 1.,
            "micro_batch_size": 1}


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = metadata_fixture(self.root)

    def test_header_budget_is_metadata_only_and_no_writes(self):
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        result = inspect_local(self.config)
        self.assertEqual(result["stored_tensor_elements"], 6)
        self.assertEqual(result["fp32_storage_estimate_bytes"]["training_actor_reference_grad_two_adam_moments"], 120)
        self.assertEqual(result["budget"]["max_sampled_tokens_upper_bound"], 96)
        self.assertFalse(result["executed_model"])
        self.assertFalse(result["queried_cuda"])
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cpu_config_and_explicit_cuda_gate(self):
        validate(self.config)
        authorize_device(self.config)
        cfg = {**self.config, "device": "cuda:0", "profile_gpu": True}
        validate(cfg)
        with self.assertRaisesRegex(ValueError, "allow-gpu"):
            authorize_device(cfg)
        authorize_device(cfg, allow_gpu=True)
        for changes in ({"profile_gpu": True}, {"profile_gpu": 1}, {"device": "cuda:1"}):
            with self.assertRaises(ValueError):
                validate({**self.config, **changes})

    def test_cli_preflight_without_site_packages_or_cuda(self):
        path = self.root / "run.json"
        path.write_text(json.dumps({**self.config, "device": "cuda:0", "profile_gpu": True}), encoding="utf-8")
        result = subprocess.run([sys.executable, "-S", "-m", "mini_agent_rl", "preflight", "--config", str(path)],
                                capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        self.assertEqual(data["device_requested"], "cuda:0")
        self.assertFalse(data["queried_cuda"])

    def test_context_and_truncated_weights_rejected(self):
        with self.assertRaisesRegex(ValueError, "context"):
            inspect_local({**self.config, "max_context_tokens": 257})
        (self.root / "model.safetensors").write_bytes(b"\xff" * 8)
        with self.assertRaisesRegex(ValueError, "header"):
            inspect_local(self.config)

    def test_shard_index_missing_or_escaping_refused(self):
        index = self.root / "model.safetensors.index.json"
        for name in ("../escape.safetensors", "absent.safetensors"):
            index.write_text(json.dumps({"weight_map": {"weight": name}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                inspect_local(self.config)
        index.write_text(json.dumps({"weight_map": {"missing": "model.safetensors"}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "index"):
            inspect_local(self.config)

    def test_sharded_header_supported(self):
        (self.root / "model.safetensors").rename(self.root / "part.safetensors")
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "part.safetensors"}}), encoding="utf-8")
        self.assertEqual(inspect_local(self.config)["stored_tensor_elements"], 6)


class DeviceProfilerTests(unittest.TestCase):
    def test_disabled_never_touches_cuda_or_sink(self):
        cuda, sink = Mock(), Mock()
        profiler = DeviceProfiler("cpu", sink, cuda=cuda)
        with profiler.span("policy_forward"):
            pass
        profiler.flush(boundary="update")
        self.assertFalse(cuda.mock_calls)
        self.assertFalse(sink.mock_calls)

    def test_timing_is_deferred_and_capacity_is_bounded(self):
        cuda, sink = Mock(), Mock()
        cuda.Event.return_value.elapsed_time.return_value = 25.
        profiler = DeviceProfiler("cuda:0", sink, enabled=True, cuda=cuda, capacity=2)
        for index in range(2):
            with profiler.span("generation_decode", sample_id=str(index)):
                pass
        cuda.synchronize.assert_not_called()
        self.assertEqual(len(profiler.pending), 2)
        with profiler.span("backward"):
            pass
        self.assertEqual(cuda.synchronize.call_count, 1)
        self.assertEqual(len(profiler.pending), 1)
        profiler.flush(boundary="group/update")
        spans = [call for call in sink.emit.call_args_list if call.args[0] == "cuda_span"]
        self.assertEqual(len(spans), 3)
        self.assertTrue(all(call.kwargs["device_seconds"] == .025 for call in spans))
        self.assertEqual(len(profiler.pending), 0)
        cuda.reset_peak_memory_stats.assert_called_once_with("cuda:0")

    def test_error_interval_preserves_original_exception(self):
        cuda, sink = Mock(), Mock()
        cuda.Event.return_value.elapsed_time.return_value = 1.
        profiler = DeviceProfiler("cuda:0", sink, enabled=True, cuda=cuda)
        failure = RuntimeError("model failed")
        with self.assertRaises(RuntimeError) as caught:
            with profiler.span("policy_forward"):
                raise failure
        self.assertIs(caught.exception, failure)
        profiler.flush(boundary="failure")
        self.assertEqual(sink.emit.call_args_list[0].kwargs["status"], "ERROR")

    def test_failed_event_record_does_not_mask_model_error(self):
        cuda, sink = Mock(), Mock()
        first, last = Mock(), Mock()
        cuda.Event.side_effect = [first, last]
        last.record.side_effect = RuntimeError("device lost")
        profiler = DeviceProfiler("cuda:0", sink, enabled=True, cuda=cuda)
        failure = ValueError("original failure")
        with self.assertRaises(ValueError) as caught:
            with profiler.span("policy_forward"):
                raise failure
        self.assertIs(caught.exception, failure)
        self.assertEqual(profiler.pending, [])
        self.assertTrue(failure.__notes__)


HAS_LM = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "tokenizers", "safetensors"))


@unittest.skipUnless(HAS_LM, "Optional local causal-LM dependencies unavailable")
class DeviceGateTests(unittest.TestCase):
    def test_unapproved_cuda_refused_before_model_load_or_probe(self):
        from mini_agent_rl.llm.controller import run
        from mini_agent_rl.llm.model import LocalCausalLM
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = {**metadata_fixture(root), "device": "cuda:0"}
            with patch("torch.cuda.is_available", side_effect=AssertionError("No probe")), \
                    patch("mini_agent_rl.llm.model.local_files_hash", side_effect=AssertionError("No weight reads")):
                with self.assertRaisesRegex(ValueError, "allow-gpu"):
                    LocalCausalLM(cfg)
                with self.assertRaisesRegex(ValueError, "allow-gpu"):
                    run(cfg, root / "output")
                self.assertFalse((root / "output").exists())

    def test_unavailable_cuda_after_opt_in_is_explicit(self):
        from mini_agent_rl.llm.model import LocalCausalLM
        with tempfile.TemporaryDirectory() as directory:
            cfg = {**metadata_fixture(Path(directory)), "device": "cuda:0"}
            with patch("torch.cuda.is_available", return_value=False), \
                    patch("mini_agent_rl.llm.model.local_files_hash", side_effect=AssertionError("No weight reads")):
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    LocalCausalLM(cfg, allow_gpu=True)

    def test_real_cpu_model_run_never_executes_cuda(self):
        from mini_agent_rl.llm.controller import run
        from lm_fixture import config, make_model
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_model(root / "model")
            # AdamW itself queries availability even for CPU parameters.
            with patch("torch.cuda.is_available", return_value=False), \
                    patch("torch.cuda.Event", side_effect=AssertionError("No GPU events")), \
                    patch("torch.cuda.synchronize", side_effect=AssertionError("No GPU barrier")), \
                    patch("torch.cuda.get_rng_state", side_effect=AssertionError("No GPU RNG")):
                result = run(config(root / "model", updates=1), root / "out")
            self.assertEqual(result["completed_updates"], 1)
            self.assertGreater(result["workload_wall_seconds_including_checkpoints"], 0)
            records = [json.loads(line) for line in (root / "out/events.jsonl").read_text().splitlines()]
            self.assertFalse(any(row["event"].startswith("cuda_") for row in records))
