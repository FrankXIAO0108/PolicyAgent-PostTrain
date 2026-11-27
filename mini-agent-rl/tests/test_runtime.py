"""Behavioral invariants of the CPU teaching runtime, using only unittest."""
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from mini_agent_rl.buffer import GroupBuffer
from mini_agent_rl.checkpoint import load_checkpoint
from mini_agent_rl.contracts import PolicySnapshot, Task, canonical, digest
from mini_agent_rl.controller import run, source_hashes, validate_config
from mini_agent_rl.environments.arithmetic import ArithmeticEnvironment
from mini_agent_rl.learner import ToyGRPOLearner, advantages, token_loss_and_gradient
from mini_agent_rl.observability import Events
from mini_agent_rl.policies.toy import ToyPolicy
from mini_agent_rl.rollout import RolloutFailure, RolloutWorker
from mini_agent_rl.weights import WeightPublisher

ROOT = Path(__file__).resolve().parents[1]


def settings():
    return json.loads((ROOT / "configs/toy.json").read_text(encoding="utf-8"))


def group_at(directory):
    policy = ToyPolicy(PolicySnapshot(0, "toy_scalar", '{"logit":0.0}'))
    worker = RolloutWorker(ArithmeticEnvironment, Events(directory / "events.jsonl"), 3, 32)
    return worker.collect_group(Task("task", 4, "add"), policy, "g0", [1, 2, 3, 4]), policy


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_complete_group_has_action_and_observation_masks(self):
        group, policy = group_at(self.path)
        group.validate(4, policy.snapshot)
        self.assertEqual({r.reward for r in group.trajectories}, {0., 1.})
        for row in group.trajectories:
            self.assertEqual(sum(row.model_mask), 3)
            self.assertEqual(len(row.transitions), 3)
            self.assertGreater(len(row.token_ids), sum(row.model_mask))

    def test_observation_cannot_be_relabelled_as_policy_token(self):
        group, _ = group_at(self.path)
        row = group.trajectories[0]
        mask = list(row.model_mask)
        mask[1] = 1
        with self.assertRaisesRegex(ValueError, "training view"):
            replace(row, model_mask=tuple(mask)).validate()

    def test_partial_group_and_stale_policy_are_rejected(self):
        group, policy = group_at(self.path)
        buffer = GroupBuffer()
        with self.assertRaises(ValueError):
            buffer.put(replace(group, trajectories=group.trajectories[:3]), group_size=4, snapshot=policy.snapshot)
        with self.assertRaises(ValueError):
            buffer.put(group, group_size=4, snapshot=replace(policy.snapshot, version=1))
        self.assertEqual(buffer.ready, {})

    def test_same_version_different_weights_are_rejected(self):
        group, policy = group_at(self.path)
        with self.assertRaisesRegex(ValueError, "identity"):
            group.validate(4, replace(policy.snapshot, state_json='{"logit":1.0}'))

    def test_bounded_buffer_and_duplicate_consumption(self):
        group, policy = group_at(self.path)
        other = replace(group, group_id="g1", trajectories=tuple(
            replace(r, group_id="g1", sample_id=f"g1/c{i}") for i, r in enumerate(group.trajectories)))
        buffer = GroupBuffer(1)
        buffer.put(group, group_size=4, snapshot=policy.snapshot)
        with self.assertRaises(BufferError):
            buffer.put(other, group_size=4, snapshot=policy.snapshot)
        leased = buffer.lease("g0")
        self.assertIs(leased, group)
        with self.assertRaises(RuntimeError):
            buffer.state_dict()
        buffer.ack("g0")
        with self.assertRaises(ValueError):
            buffer.put(group, group_size=4, snapshot=policy.snapshot)
        forged = replace(other, trajectories=tuple(
            replace(r, sample_id=f"g0/c{i}") for i, r in enumerate(other.trajectories)))
        with self.assertRaisesRegex(ValueError, "Duplicate sample"):
            buffer.put(forged, group_size=4, snapshot=policy.snapshot)

    def test_environment_state_is_private_and_resettable(self):
        task = Task("t", 5, "add")
        a, b = ArithmeticEnvironment(), ArithmeticEnvironment()
        a.reset(task)
        b.reset(task)
        original = b.a
        a.a = 999
        self.assertEqual(b.a, original)
        a.reset(task)
        self.assertEqual(a.a, original)

    def test_rollout_failure_closes_environment_without_reward(self):
        env = ArithmeticEnvironment()
        worker = RolloutWorker(lambda: env, Events(self.path / "events.jsonl"), 1, 32)
        with self.assertRaises(RolloutFailure) as caught:
            worker.collect(Task("t", 5, "add"), ToyPolicy(PolicySnapshot(0, "toy_scalar", '{"logit":0}')),
                           "g", 0, 1)
        self.assertTrue(env.closed)
        self.assertEqual(len(caught.exception.transitions), 1)

    def test_reference_is_fixed_while_policy_changes(self):
        group, policy = group_at(self.path)
        learner = ToyGRPOLearner(settings(), snapshot=policy.snapshot)
        update = learner.update(group)
        self.assertLess(update["gradient"], 0)
        self.assertGreater(learner.snapshot.state()["logit"], 0)
        self.assertEqual(learner.reference_logit, 0)
        with self.assertRaises(ValueError):
            learner.update(group)

    def test_advantage_zero_variance_and_sample_standard_deviation(self):
        self.assertEqual(advantages([1., 1., 1., 1.]), (0., 0., 0., 0.))
        actual = advantages([0., 1.])
        self.assertAlmostEqual(actual[1], .5 / (math.sqrt(.5) + 1e-4))
        self.assertAlmostEqual(sum(actual), 0)

    def test_clipped_objective_derivative_against_finite_differences(self):
        for advantage in (-1., 1.):
            for ratio in (.5, 1., 1.5):
                with self.subTest(advantage=advantage, ratio=ratio):
                    new, old, ref = math.log(ratio) - 2, -2., -2.3
                    _, gradient = token_loss_and_gradient(new, old, ref, advantage, .2, .02)
                    h = 1e-6
                    plus = token_loss_and_gradient(new + h, old, ref, advantage, .2, .02)[0]
                    minus = token_loss_and_gradient(new - h, old, ref, advantage, .2, .02)[0]
                    self.assertAlmostEqual(gradient, (plus - minus) / (2 * h), places=6)

    def test_weight_publication_is_monotonic(self):
        p = WeightPublisher(PolicySnapshot(0, "toy_scalar", '{"logit":0}'))
        with self.assertRaises(ValueError):
            p.publish(PolicySnapshot(2, "toy_scalar", '{"logit":1}'))
        p.publish(PolicySnapshot(1, "toy_scalar", '{"logit":1}'))
        self.assertEqual(p.acquire().state(), {"logit": 1})

    def test_resume_matches_uninterrupted_updates(self):
        config = settings()
        full = run(config, self.path / "full")
        stopped = run(config, self.path / "stopped", stop_after=1)
        resumed = run(config, self.path / "resumed", resume=Path(stopped["checkpoint"]))
        self.assertEqual(full["logit"], resumed["logit"])
        self.assertEqual(full["policy_sha256"], resumed["policy_sha256"])
        self.assertEqual(resumed["new_trajectories"], 8)
        self.assertNotEqual(full["logit"], config["initial_logit"])
        def rows(directory):
            return [json.loads(line) for line in (directory / "updates.jsonl").read_text().splitlines()]
        self.assertEqual([r["rewards"] for r in rows(self.path / "full")],
                         [r["rewards"] for r in rows(self.path / "stopped") + rows(self.path / "resumed")])

    def test_checkpoint_rejects_corruption_and_changed_config(self):
        config = settings()
        result = run(config, self.path / "first", stop_after=1)
        checkpoint = Path(result["checkpoint"])
        with self.assertRaisesRegex(ValueError, "config/source"):
            load_checkpoint(checkpoint, digest({**config, "seed": 8}), source_hashes())
        data = json.loads(checkpoint.read_text())
        data["payload"]["completed_updates"] = 99
        checkpoint.write_text(canonical(data))
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_checkpoint(checkpoint, digest(config), source_hashes())

    def test_existing_output_is_untouched(self):
        directory = self.path / "existing"
        directory.mkdir()
        marker = directory / "keep.txt"
        marker.write_text("original")
        with self.assertRaises(FileExistsError):
            run(settings(), directory)
        self.assertEqual(list(directory.iterdir()), [marker])
        self.assertEqual(marker.read_text(), "original")

    def test_invalid_budget_does_not_create_output(self):
        bad = {**settings(), "group_size": 1}
        with self.assertRaises(ValueError):
            run(bad, self.path / "absent")
        self.assertFalse((self.path / "absent").exists())
        with self.assertRaises(ValueError):
            validate_config({**settings(), "backend": "huggingface"})

    def test_detached_copy_runs_without_site_packages_or_parent_repo(self):
        copy = self.path / "detached"
        copy.mkdir()
        shutil.copytree(ROOT / "mini_agent_rl", copy / "mini_agent_rl", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "configs", copy / "configs")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        result = subprocess.run([sys.executable, "-S", "-m", "mini_agent_rl", "demo", "--output", "run"],
                                cwd=copy, env=env, text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["completed_updates"], 3)

    def test_torch_selection_without_dependency_never_falls_back(self):
        target = self.path / "must-not-exist"
        result = subprocess.run([sys.executable, "-S", "-m", "mini_agent_rl", "demo",
                                 "--config", "configs/toy_torch.json", "--output", str(target)],
                                cwd=ROOT, text=True, capture_output=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("existing PyTorch environment", result.stderr)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
