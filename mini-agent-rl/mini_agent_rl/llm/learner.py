"""Synchronous on-policy GRPO: exact causal tokens, full group advantage, AdamW."""
import torch

from ..torch_learner import grpo_loss
from .model import weight_hash


class CausalGRPOLearner:
    def __init__(self, backend, events):
        if backend.reference is None:
            raise ValueError("Training requires the frozen reference model")
        self.backend, self.events = backend, events
        self.optimizer = torch.optim.AdamW(backend.actor.parameters(), lr=backend.config["learning_rate"],
                                           weight_decay=0., foreach=False)

    def update(self, group):
        backend, config = self.backend, self.backend.config
        backend.invalidate_generation_sessions("learner_update")
        backend.assert_snapshot(backend.snapshot)
        group.validate(config["group_size"], backend.snapshot)
        if len({r.prompt_token_ids for r in group.trajectories}) != 1:
            raise ValueError("GRPO group contains different initial prompts")
        if any(r.tokenizer_sha256 != backend.tokenizer_sha256 for r in group.trajectories):
            raise ValueError("Tokenizer binding mismatch")
        before = weight_hash(backend.actor)
        rewards = torch.tensor([r.reward for r in group.trajectories], dtype=torch.float32, device=backend.device)
        advantages = (rewards - rewards.mean()) / (rewards.std(correction=1) + 1e-4)
        self.optimizer.zero_grad(set_to_none=True)
        total_loss, maximum_logprob_error = 0., 0.
        model_tokens = 0
        try:
            for index, row in enumerate(group.trajectories):
                mask = torch.tensor([row.model_mask], dtype=torch.bool, device=backend.device)
                old = torch.tensor([row.behavior_logprobs], dtype=torch.float32, device=backend.device)
                with self.events.span("reference_forward", row=index), backend.profiler.span("reference_forward", row=index):
                    with torch.no_grad():
                        ref = backend.completion_logprobs(backend.reference, row.prompt_token_ids, row.token_ids)
                with self.events.span("policy_forward", row=index), backend.profiler.span("policy_forward", row=index):
                    new = backend.completion_logprobs(backend.actor, row.prompt_token_ids, row.token_ids)
                difference = (new.detach()[mask] - old[mask]).abs().max().item()
                maximum_logprob_error = max(maximum_logprob_error, difference)
                if difference > 1e-4:
                    raise ValueError("Behavior/scoring logprob mismatch before backward")
                # Each row uses fixed length normalization. Divide by the full
                # group size so microbatch accumulation equals the group loss.
                loss = grpo_loss(new, old, ref, advantages[index:index + 1], mask,
                                 max_completion_tokens=config["max_completion_tokens"],
                                 epsilon=config["clip_epsilon"], beta=config["beta"]) / len(group.trajectories)
                with self.events.span("backward", row=index), backend.profiler.span("backward", row=index):
                    loss.backward()
                total_loss += loss.item()
                model_tokens += sum(row.model_mask)
            parameters = [p for p in backend.actor.parameters() if p.grad is not None]
            if not parameters or not all(bool(torch.isfinite(p.grad).all()) for p in parameters):
                raise FloatingPointError("Missing or nonfinite model gradients")
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, config["max_grad_norm"], error_if_nonfinite=True)
            with self.events.span("optimizer_step"), backend.profiler.span("optimizer_step"):
                self.optimizer.step()
            if not all(bool(torch.isfinite(p).all()) for p in backend.actor.parameters()):
                raise FloatingPointError("Nonfinite model parameters after update; run must stop")
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        if weight_hash(backend.reference) != backend.reference_sha256:
            raise RuntimeError("Frozen reference changed")
        backend.version += 1
        backend.snapshot = backend.make_snapshot()
        after = weight_hash(backend.actor)
        return {"loss": total_loss, "advantages": advantages.tolist(), "rewards": rewards.tolist(),
                "gradient_norm_before_clip": float(grad_norm), "max_behavior_logprob_error": maximum_logprob_error,
                "model_tokens": model_tokens, "optimizer": "torch_adamw_full_parameters",
                "microsteps": len(group.trajectories), "policy_version": backend.version,
                "weights_before_sha256": before, "weights_after_sha256": after,
                "parameters_changed": before != after, "reference_unchanged": True}
