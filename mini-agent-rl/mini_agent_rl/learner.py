"""Scalar GRPO teaching reference: clipped sampled loss, reference KL, exact derivative.

Uses SGD on ONE Bernoulli logit. No autograd/LLM/LoRA training is implemented here.
The normalization is Dr-GRPO style: group_size * fixed completion budget.
"""
import math
import statistics

from .contracts import PolicySnapshot, canonical
from .policies.toy import CORRECT, INCORRECT, logprob, probability


def advantages(rewards):
    if len(rewards) < 2 or not all(math.isfinite(x) for x in rewards):
        raise ValueError("Need at least two finite group rewards")
    mean = statistics.mean(rewards)
    scale = statistics.stdev(rewards) + 1e-4
    return tuple((value - mean) / scale for value in rewards)


def token_loss_and_gradient(new_logp, old_logp, reference_logp, advantage, epsilon, beta):
    """Returns loss and d(loss)/d(new_logp), before masking/normalization."""
    ratio = math.exp(new_logp - old_logp)
    clipped = min(1 + epsilon, max(1 - epsilon, ratio))
    unclipped_term, clipped_term = ratio * advantage, clipped * advantage
    derivative = ratio * advantage if unclipped_term <= clipped_term else 0.0
    delta = reference_logp - new_logp
    kl = math.exp(delta) - delta - 1
    return -min(unclipped_term, clipped_term) + beta * kl, -derivative + beta * (1 - math.exp(delta))


class ToyGRPOLearner:
    def __init__(self, config, snapshot=None, reference_logit=None):
        self.config = config
        self.snapshot = snapshot or PolicySnapshot(0, "toy_scalar", canonical({"logit": config["initial_logit"]}))
        self.reference_logit = config["initial_logit"] if reference_logit is None else reference_logit

    def update(self, group):
        group.validate(self.config["group_size"], self.snapshot)
        logit = self.snapshot.state()["logit"]
        group_advantages = advantages([r.reward for r in group.trajectories])
        loss, gradient = 0.0, 0.0
        denominator = len(group.trajectories) * self.config["max_completion_tokens"]
        for row, advantage in zip(group.trajectories, group_advantages, strict=True):
            if len(row.token_ids) > self.config["max_completion_tokens"]:
                raise ValueError("Loss budget differs from rollout")
            for token, mask, old in zip(row.token_ids, row.model_mask, row.behavior_logprobs, strict=True):
                if not mask:
                    continue
                if token not in (1, 2, CORRECT, INCORRECT):
                    raise ValueError("Toy learner received a non-action model token")
                new = logprob(token, logit)
                if not math.isclose(old, new, rel_tol=0, abs_tol=1e-10):
                    raise ValueError("Behavior logprob inconsistent with synchronous policy")
                term, dlogp = token_loss_and_gradient(new, old, logprob(token, self.reference_logit),
                                                     advantage, self.config["clip_epsilon"], self.config["beta"])
                loss += term / denominator
                if token in (CORRECT, INCORRECT):
                    gradient += dlogp * ((token == CORRECT) - probability(logit)) / denominator
        new_logit = logit - self.config["learning_rate"] * gradient
        if not all(math.isfinite(x) for x in (loss, gradient, new_logit)):
            raise FloatingPointError("Nonfinite optimizer update")
        self.snapshot = PolicySnapshot(self.snapshot.version + 1, "toy_scalar", canonical({"logit": new_logit}))
        return {"loss": loss, "gradient": gradient, "advantages": group_advantages,
                "logit_before": logit, "logit_after": new_logit,
                "policy_version": self.snapshot.version, "optimizer": "scalar_sgd"}

    def state_dict(self):
        from dataclasses import asdict
        return {"snapshot": asdict(self.snapshot), "reference_logit": self.reference_logit,
                "optimizer": {"name": "scalar_sgd", "learning_rate": self.config["learning_rate"],
                              "momentum": None}}

