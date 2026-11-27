"""Optional CPU-only autograd parity. No downloads or installed-dependency changes."""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from mini_agent_rl.contracts import PolicySnapshot, canonical, digest
from mini_agent_rl.controller import run
from mini_agent_rl.learner import ToyGRPOLearner, token_loss_and_gradient
from test_runtime import group_at, settings

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from mini_agent_rl.torch_learner import TorchToyGRPOLearner, grpo_loss


@unittest.skipUnless(HAS_TORCH, "Optional PyTorch unavailable; standard-library runtime remains testable")
class TorchLearnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_loss_and_gradient_match_reference_including_clipped_regions(self):
        for advantage in (-1., 0., 1.):
            for ratio in (.5, 1., 1.5):
                for beta in (0., .02):
                    with self.subTest(advantage=advantage, ratio=ratio, beta=beta):
                        value = math.log(ratio) - 2
                        new = torch.tensor([[value]], dtype=torch.float64, requires_grad=True)
                        old = torch.tensor([[-2.]], dtype=torch.float64, requires_grad=True)
                        ref = torch.tensor([[-2.3]], dtype=torch.float64, requires_grad=True)
                        adv = torch.tensor([advantage], dtype=torch.float64, requires_grad=True)
                        loss = grpo_loss(new, old, ref, adv, torch.ones_like(new),
                                         max_completion_tokens=32, epsilon=.2, beta=beta)
                        loss.backward()
                        expected_loss, expected_grad = token_loss_and_gradient(value, -2, -2.3, advantage, .2, beta)
                        self.assertAlmostEqual(loss.item(), expected_loss / 32, places=12)
                        self.assertAlmostEqual(new.grad.item(), expected_grad / 32, places=12)
                        self.assertIsNone(old.grad)
                        self.assertIsNone(ref.grad)
                        self.assertIsNone(adv.grad)

    def test_observations_and_padding_have_zero_gradient(self):
        new = torch.tensor([[-.7, float("nan"), -.4], [-.9, -1000., 1000.]],
                           dtype=torch.float64, requires_grad=True)
        old = torch.tensor([[-.8, float("inf"), -.5], [-.9, float("nan"), 1000.]], dtype=torch.float64)
        mask = torch.tensor([[1, 0, 1], [1, 0, 0]])
        advantage = torch.tensor([1., -1.], dtype=torch.float64)
        loss = grpo_loss(new, old, old, advantage, mask, max_completion_tokens=32, epsilon=.2, beta=.02)
        loss.backward()
        self.assertTrue(torch.isfinite(new.grad).all())
        self.assertTrue((new.grad[mask == 0] == 0).all())
        expected = sum(token_loss_and_gradient(new[i, j].item(), old[i, j].item(),
                                              old[i, j].item(), advantage[i].item(), .2, .02)[0]
                       for i, j in ((0, 0), (0, 2), (1, 0))) / 64
        self.assertAlmostEqual(loss.item(), expected, places=12)

    def test_real_group_parameter_update_matches_analytic(self):
        group, policy = group_at(self.path)
        analytic = ToyGRPOLearner(settings(), policy.snapshot)
        auto = TorchToyGRPOLearner(settings(), policy.snapshot)
        a, b = analytic.update(group), auto.update(group)
        for key in ("loss", "gradient", "logit_before", "logit_after"):
            self.assertAlmostEqual(a[key], b[key], places=12)
        self.assertEqual(auto.logit.device.type, "cpu")
        self.assertEqual(auto.logit.dtype, torch.float64)
        self.assertEqual(auto.reference_logit, 0)
        self.assertLess(b["gradient"], 0)
        with self.assertRaises(ValueError):
            auto.update(group)

    def test_zero_variance_group_still_has_valid_backward(self):
        group, policy = group_at(self.path)
        rows = []
        # Use valid repeated same-behavior candidates with unique identities.
        for i in range(4):
            rows.append(replace(group.trajectories[0], sample_id=f"g0/c{i}", candidate_index=i))
        learner = TorchToyGRPOLearner(settings(), policy.snapshot)
        result = learner.update(replace(group, trajectories=tuple(rows)))
        self.assertEqual(result["advantages"], [0.] * 4)
        self.assertEqual(result["gradient"], 0.)
        self.assertEqual(result["logit_after"], 0.)

    def test_forged_mask_or_behavior_logprob_rejected_before_update(self):
        group, policy = group_at(self.path)
        row = group.trajectories[0]
        learner = TorchToyGRPOLearner(settings(), policy.snapshot)
        mask = list(row.model_mask)
        mask[1] = 1
        bad = replace(row, model_mask=tuple(mask))
        with self.assertRaises(ValueError):
            learner.update(replace(group, trajectories=(bad, *group.trajectories[1:])))
        # Alter both views consistently: identity alone cannot verify behavior probabilities.
        logps = list(row.behavior_logprobs)
        logps[-2] -= .1
        transition = row.transitions[-1]
        transition = replace(transition, decision=replace(transition.decision, logprobs=(logps[-2],)))
        bad = replace(row, behavior_logprobs=tuple(logps), transitions=(*row.transitions[:-1], transition))
        with self.assertRaisesRegex(ValueError, "Behavior logprob"):
            learner.update(replace(group, trajectories=(bad, *group.trajectories[1:])))
        self.assertEqual(learner.logit.item(), 0.)
        self.assertEqual(learner.snapshot.version, 0)

    def test_nonfinite_loss_inputs_rejected(self):
        values = torch.tensor([[float("nan")]], dtype=torch.float64, requires_grad=True)
        with self.assertRaises(FloatingPointError):
            grpo_loss(values, values, values, torch.ones(1), torch.ones_like(values),
                      max_completion_tokens=32, epsilon=.2, beta=.02)

    def test_nonzero_reference_kl_matches_analytic(self):
        group, policy = group_at(self.path)
        a = ToyGRPOLearner(settings(), policy.snapshot, reference_logit=.8)
        b = TorchToyGRPOLearner(settings(), policy.snapshot, reference_logit=.8)
        expected, actual = a.update(group), b.update(group)
        self.assertGreater(actual["loss"], 0.)
        for key in ("loss", "gradient", "logit_after"):
            self.assertAlmostEqual(expected[key], actual[key], places=12)

    def test_checkpoint_resume_is_exact_and_optimizer_state_is_present(self):
        config = {**settings(), "learner": "torch"}
        full = run(config, self.path / "full")
        part = run(config, self.path / "part", stop_after=1)
        checkpoint = Path(part["checkpoint"])
        saved = json.loads(checkpoint.read_text())["payload"]["learner"]
        self.assertEqual(saved["optimizer"]["name"], "torch_sgd")
        self.assertEqual(saved["optimizer"]["state_dict"]["param_groups"][0]["lr"], .5)
        resumed = run(config, self.path / "resumed", resume=checkpoint)
        self.assertEqual(full["policy_sha256"], resumed["policy_sha256"])
        self.assertEqual(full["logit"], resumed["logit"])
        self.assertEqual(resumed["new_trajectories"], 8)

    def test_resume_rejects_optimizer_and_runtime_drift_before_output(self):
        config = {**settings(), "learner": "torch"}
        part = run(config, self.path / "part", stop_after=1)
        original = json.loads(Path(part["checkpoint"]).read_text())
        for field in ("optimizer", "runtime", "reference"):
            data = deepcopy(original)
            state = data["payload"]["learner"]
            if field == "optimizer":
                state["optimizer"]["state_dict"]["param_groups"][0]["lr"] = 10
            elif field == "runtime":
                state["torch_version"] = "other"
            else:
                state["reference_logit"] = .5
            data["sha256"] = digest(data["payload"])
            checkpoint = self.path / f"{field}.json"
            checkpoint.write_text(canonical(data))
            with self.assertRaises(ValueError):
                run(config, self.path / field, resume=checkpoint)
            self.assertFalse((self.path / field).exists())

    def test_invalid_parameter_snapshot_is_rejected(self):
        with self.assertRaises(ValueError):
            TorchToyGRPOLearner(settings(), PolicySnapshot(0, "other", '{"logit":0}'))


if __name__ == "__main__":
    unittest.main()
