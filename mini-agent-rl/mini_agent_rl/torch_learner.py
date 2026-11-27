"""Optional CPU float64 autograd learner for the same scalar policy.

No model download, CUDA, LoRA or LLM training. Imported only when selected.
"""
from copy import deepcopy
from dataclasses import asdict
import math

import torch
from torch.nn import functional as F

from .contracts import PolicySnapshot, canonical
from .policies.toy import CORRECT, INCORRECT


def grpo_loss(new_logps, old_logps, ref_logps, group_advantages, model_mask,
              *, max_completion_tokens, epsilon, beta):
    """Batched Dr-GRPO objective. Only new_logps participate in autograd."""
    if new_logps.ndim != 2 or min(new_logps.shape) <= 0:
        raise ValueError("Expected nonempty [batch, sequence] logprobs")
    if not all(x.shape == new_logps.shape for x in (old_logps, ref_logps, model_mask)):
        raise ValueError("Mask/logprob shape mismatch")
    if group_advantages.shape != (new_logps.shape[0],):
        raise ValueError("Expected one advantage per trajectory")
    if (type(max_completion_tokens) is not int or max_completion_tokens < new_logps.shape[1]
            or not 0 < epsilon < 1 or not math.isfinite(beta) or beta < 0):
        raise ValueError("Invalid loss budget/coefficients")
    if not bool(((model_mask == 0) | (model_mask == 1)).all()):
        raise ValueError("Expected binary mask")
    mask = model_mask.bool()
    if not bool(mask.any(dim=1).all()):
        raise ValueError("Empty model-token trajectory")
    if not all(bool(torch.isfinite(x[mask]).all()) for x in (new_logps, old_logps, ref_logps)):
        raise FloatingPointError("Nonfinite model logprob")
    if not bool(torch.isfinite(group_advantages).all()):
        raise FloatingPointError("Nonfinite advantage")
    # Replace masked placeholders BEFORE exponentiation, not after it.
    zeros = torch.zeros_like(new_logps)
    new = torch.where(mask, new_logps, zeros)
    old = torch.where(mask, old_logps.detach(), zeros)
    ref = torch.where(mask, ref_logps.detach(), zeros)
    advantage = group_advantages.detach().unsqueeze(1)
    ratio = torch.exp(new - old)
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)
    delta = ref - new
    kl = torch.exp(delta) - delta - 1
    loss = ((-surrogate + beta * kl) * mask).sum() / (new.shape[0] * max_completion_tokens)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite objective")
    return loss


class TorchToyGRPOLearner:
    def __init__(self, config, snapshot=None, reference_logit=None):
        self.config = config
        self.snapshot = snapshot or PolicySnapshot(0, "toy_scalar", canonical({"logit": config["initial_logit"]}))
        if self.snapshot.backend != "toy_scalar":
            raise ValueError("Torch toy learner requires toy_scalar policy")
        self.reference_logit = config["initial_logit"] if reference_logit is None else reference_logit
        value = self.snapshot.state()["logit"]
        if not all(math.isfinite(x) for x in (value, self.reference_logit)):
            raise ValueError("Nonfinite policy/reference state")
        self.logit = torch.nn.Parameter(torch.tensor(value, dtype=torch.float64, device="cpu"))
        self.optimizer = torch.optim.SGD([self.logit], lr=config["learning_rate"], foreach=False)

    @staticmethod
    def _logprobs(tokens, logit):
        return torch.where(tokens == CORRECT, F.logsigmoid(logit),
                           torch.where(tokens == INCORRECT, F.logsigmoid(-logit), logit * 0))

    def update(self, group):
        group.validate(self.config["group_size"], self.snapshot)
        before = self.snapshot.state()["logit"]
        if self.logit.item() != before:
            raise ValueError("Learner parameter differs from published snapshot")
        width = max(len(row.token_ids) for row in group.trajectories)
        if width > self.config["max_completion_tokens"]:
            raise ValueError("Loss budget differs from rollout")
        tokens = torch.zeros((len(group.trajectories), width), dtype=torch.int64, device="cpu")
        mask = torch.zeros_like(tokens, dtype=torch.bool)
        old = torch.zeros_like(tokens, dtype=torch.float64)
        for index, row in enumerate(group.trajectories):
            size = len(row.token_ids)
            tokens[index, :size] = torch.tensor(row.token_ids, dtype=torch.int64, device="cpu")
            mask[index, :size] = torch.tensor(row.model_mask, dtype=torch.bool, device="cpu")
            old[index, :size] = torch.tensor(row.behavior_logprobs, dtype=torch.float64, device="cpu")
        if not bool(((tokens[mask] >= 1) & (tokens[mask] <= 4)).all()):
            raise ValueError("Toy learner received a non-action model token")
        rewards = torch.tensor([row.reward for row in group.trajectories], dtype=torch.float64, device="cpu")
        group_advantages = (rewards - rewards.mean()) / (rewards.std(correction=1) + 1e-4)
        new = self._logprobs(tokens, self.logit)
        if not torch.allclose(new.detach()[mask], old[mask], atol=1e-10, rtol=0):
            raise ValueError("Behavior logprob inconsistent with synchronous policy")
        reference = torch.tensor(self.reference_logit, dtype=torch.float64, device="cpu")
        ref = self._logprobs(tokens, reference)
        loss = grpo_loss(new, old, ref, group_advantages, mask,
                         max_completion_tokens=self.config["max_completion_tokens"],
                         epsilon=self.config["clip_epsilon"], beta=self.config["beta"])
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.logit.grad is None or not bool(torch.isfinite(self.logit.grad)):
            raise FloatingPointError("Nonfinite/missing gradient")
        gradient = self.logit.grad.item()
        candidate = self.logit.detach() - self.config["learning_rate"] * self.logit.grad
        if not bool(torch.isfinite(candidate)):
            raise FloatingPointError("Nonfinite prospective optimizer update")
        self.optimizer.step()
        after = self.logit.item()
        self.snapshot = PolicySnapshot(self.snapshot.version + 1, "toy_scalar", canonical({"logit": after}))
        return {"loss": loss.item(), "gradient": gradient, "advantages": group_advantages.tolist(),
                "logit_before": before, "logit_after": after,
                "policy_version": self.snapshot.version, "optimizer": "torch_sgd"}

    def state_dict(self):
        return {"snapshot": asdict(self.snapshot), "reference_logit": self.reference_logit,
                "learner_type": "torch", "torch_version": torch.__version__, "dtype": "float64", "device": "cpu",
                "optimizer": {"name": "torch_sgd", "state_dict": deepcopy(self.optimizer.state_dict())}}

    def restore_optimizer(self, state):
        if (state.get("learner_type") != "torch" or state.get("torch_version") != torch.__version__
                or state.get("dtype") != "float64" or state.get("device") != "cpu"
                or state["optimizer"].get("name") != "torch_sgd"):
            raise ValueError("Checkpoint torch learner/runtime mismatch")
        saved_optimizer = state["optimizer"]["state_dict"]
        # Only plain SGD is supported. Validate all flags rather than silently
        # accepting momentum/weight decay or changed learning rates on resume.
        if saved_optimizer != self.optimizer.state_dict():
            raise ValueError("Checkpoint optimizer contract mismatch")
        self.optimizer.load_state_dict(deepcopy(saved_optimizer))

