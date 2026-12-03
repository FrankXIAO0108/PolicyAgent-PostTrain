"""CPU PPO on fresh counter actions, with a shared causal backbone and a learned value head."""
from datetime import datetime, timezone
import math
from pathlib import Path
import re

from contracts.json_io import canonical_json_sha256
from . import sft_lm as lm
from ._artifact_io import write_new
from .credit import Token, token_prefix_hashes
from .replay import CounterTools
from .rewards import StepRule, score_episode
from .rsft_candidates import _draw
from .sft_counter import _execute
from .sft_token_evidence import CODEC_SHA256
from .training import PPO, Rollout, evaluate_objective


def new_critic(actor):
    import torch

    with torch.random.fork_rng(devices=[]):
        head = torch.nn.Linear(actor.config.n_embd, 1, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    return head


critic_sha256 = lm.weights_sha256


def save_critic(critic, path, *, actor_sha256):
    from safetensors.torch import save

    if not isinstance(actor_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", actor_sha256):
        raise ValueError("Supply the matching actor checkpoint digest")
    write_new(Path(path), save(critic.state_dict(), metadata={"actor_sha256": actor_sha256,
                                                               "critic_sha256": critic_sha256(critic)}))


def load_critic(actor, path):
    from safetensors import safe_open

    with safe_open(str(Path(path).resolve()), framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        if metadata.get("actor_sha256") != lm.weights_sha256(actor):
            raise ValueError("Saved critic belongs to a different actor checkpoint")
        state = {name: file.get_tensor(name) for name in file.keys()}
    head = new_critic(actor)
    head.load_state_dict(state, strict=True)
    if metadata.get("critic_sha256") != critic_sha256(head):
        raise ValueError("Loaded critic weights differ from their saved digest")
    return head.eval()


def _scores(actor, critic, prompt, emitted, temperature):
    """Each causal prefix predicts both the next action token and its pre-action value."""
    import torch

    ids = torch.tensor([[*prompt, *emitted[:-1]]], dtype=torch.long, device="cpu")
    out = actor(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, output_hidden_states=True)
    logits = out.logits[0, len(prompt) - 1:].double()
    logps = (logits / temperature).log_softmax(-1)
    chosen = torch.tensor(emitted, dtype=torch.long, device="cpu")
    observed = logps.gather(1, chosen[:, None]).squeeze(1)
    values = critic(out.hidden_states[-1][0, len(prompt) - 1:]).squeeze(-1).double()
    if not torch.isfinite(observed).all() or not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite policy log probability or value prediction")
    return observed, values


def score_ppo_reward(episode_id, task_id, task_success, step, recipe=None, *, experiment_id=None):
    """Score public execution evidence, then map the engine's unit range to signed terminal feedback."""
    if recipe is None:
        recipe = {"weights": {"task_completion": 1.0}}
    if not isinstance(recipe, dict) or "weights" not in recipe or set(recipe) - {"weights", "step_budget"}:
        raise ValueError("Specify reward weights and optionally a step budget")
    if not isinstance(recipe["weights"], dict):
        raise ValueError("PPO reward weights must map component names to weights")
    # A returned tool receipt is observable even when the action missed the goal.
    observed = {**step, "command_executed": step["tool_result"] is not None}
    episode = {"episode_id": episode_id, "experiment_id": experiment_id, "task_id": task_id,
               "task_success": task_success, "steps": [observed]}
    rule = StepRule("command_executed", float, "1 when the counter tool returned an execution receipt")
    score = score_episode(episode, **recipe, extra_rules={"executable_command": rule})
    if score["episode_reward"] is None:
        raise ValueError("Configured PPO reward requires unavailable execution evidence")
    return {**score, "training_transform": "signed-unit-v1: 2 * episode_reward - 1",
            "training_reward": 2.0 * score["episode_reward"] - 1.0}


def _sample(actor, critic, task, seed, round_number, member, actor_hash, temperature, budget, reward_config, experiment_id):
    import torch

    started_at = datetime.now(timezone.utc).isoformat()
    task_id = task["task_id"]
    stream_hash = canonical_json_sha256(["counter-ppo-rollout-v1", seed, round_number, actor_hash, task_id, member])
    sampling_seed = int(stream_hash[:16], 16) % (2 ** 63)
    generator = torch.Generator(device="cpu").manual_seed(sampling_seed)
    prompt = lm.prefix_ids(task["input"])
    emitted, model_scores, old = _draw(actor, prompt, generator, temperature, budget)
    logp, values = _scores(actor, critic, prompt, emitted, temperature)
    if not torch.allclose(logp, logp.new_tensor(old), atol=2e-5, rtol=1e-6):
        raise ValueError("Rollout probabilities differ from the behavior-policy forward")
    text, ended = lm.decode_generated(emitted)
    world = CounterTools(task["metadata"]["initial"])
    executed_at = datetime.now(timezone.utc).isoformat()
    step, stop, success = _execute(world, task["metadata"]["goal"], text, ended, over_budget=False)
    step.timestamp = executed_at
    episode_id = f"round-{round_number}/{task_id}/member-{member}"
    recorded_step = step.model_dump()
    score = score_ppo_reward(episode_id, task_id, success, recorded_step, reward_config, experiment_id=experiment_id)
    reward = score["training_reward"]
    old_values = values.tolist()
    return {"episode_id": episode_id, "experiment_id": experiment_id, "task_id": task_id,
            "timestamp": started_at, "member": member, "sampling_seed": sampling_seed, "prompt_ids": prompt, "generated_ids": emitted,
            "mask": [False] * len(prompt) + [True] * len(emitted), "action_id": step.action_id, "step_id": step.step_id,
            "prefix_sha256": list(token_prefix_hashes(prompt, emitted)), "model_logprobs": model_scores,
            "old_logprobs": old, "old_values": old_values, "advantages": [reward - v for v in old_values],
            "token_rewards": [0.] * (len(emitted) - 1) + [reward], "returns": [reward] * len(emitted),
            "decoded": text, "ended_with_eos": ended, "termination_reason": stop, "task_success": success,
            "initial": task["metadata"]["initial"], "goal": task["metadata"]["goal"], "final_state": world.value,
            "reward": reward, "reward_evidence": score, "step": recorded_step}


def _check_adapter(row, before, now, new_logp, values, loss, clip, coefficient):
    """Cross-check the differentiable objective against the platform's existing PPO adapter."""
    tokens = tuple(
        Token(row["episode_id"], row["step_id"], row["action_id"], i, token, True, "fresh PPO categorical draw",
              logprob=new_logp[i], old_logprob=row["old_logprobs"][i], advantage=row["advantages"][i],
              sources={"logprob": "current temperature-adjusted policy", "old_logprob": "behavior sampling forward",
                       "advantage": "undiscounted terminal return minus frozen pre-action value"},
              score_models={"logprob": now, "old_logprob": before}, tokenizer_sha256=CODEC_SHA256,
              prefix_sha256=row["prefix_sha256"][i])
        for i, token in enumerate(row["generated_ids"])
    )
    rollout = Rollout(row["task_id"], canonical_json_sha256(row["prompt_ids"]), before, tokens, row["reward"],
                      prompt_token_ids=tuple(row["prompt_ids"]), tokenizer_sha256=CODEC_SHA256)
    ref = evaluate_objective(PPO(rollout, dict(enumerate(values)), dict(enumerate(row["returns"])), clip, coefficient))
    if not math.isclose(ref["loss"], loss, abs_tol=1e-10, rel_tol=1e-9):
        raise ValueError("Differentiable loss differs from the PPO objective adapter")


def _epoch(actor, critic, rollouts, behavior_hash, optimizer, temperature, clip, coefficient):
    import torch

    actor_before, critic_before = lm.weights_sha256(actor), critic_sha256(critic)
    actor_terms, critic_terms, predictions = [], [], []
    outside = active = 0
    with torch.set_grad_enabled(optimizer is not None):
        for row in rollouts:
            logp, values = _scores(actor, critic, row["prompt_ids"], row["generated_ids"], temperature)
            ratios = (logp - logp.new_tensor(row["old_logprobs"])).exp()
            if not torch.isfinite(ratios).all():
                raise FloatingPointError("Nonfinite importance ratio")
            advantages = logp.new_tensor(row["advantages"])
            raw = ratios * advantages
            clipped = ratios.clamp(1. - clip, 1. + clip) * advantages
            policy = -torch.minimum(raw, clipped)
            value = (values - values.new_tensor(row["returns"])).square()
            lp, predicted_values = logp.detach().tolist(), values.detach().tolist()
            _check_adapter(row, behavior_hash, actor_before, lp, predicted_values,
                           float((policy + coefficient * value).detach().mean()), clip, coefficient)
            actor_terms.append(policy)
            critic_terms.append(value)
            outside += int(((ratios < 1. - clip) | (ratios > 1. + clip)).sum())
            active += int((raw > clipped).sum())
            predictions.append({"episode_id": row["episode_id"], "logprobs": lp, "values": predicted_values,
                                "ratios": ratios.detach().tolist()})
        actor_loss = torch.cat(actor_terms).mean()
        value_mse = torch.cat(critic_terms).mean()
        loss = actor_loss + coefficient * value_mse
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite PPO loss")
        actor_grad = critic_grad = None
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            def grad_norm(model):
                gradients = [p.grad.detach().double().norm() for p in model.parameters() if p.grad is not None]
                norm = torch.stack(gradients).norm().item()
                if not math.isfinite(norm):
                    raise FloatingPointError("Nonfinite PPO gradient")
                return norm

            actor_grad, critic_grad = grad_norm(actor), grad_norm(critic)
            optimizer.step()
            if any(not torch.isfinite(p).all() for model in (actor, critic) for p in model.parameters()):
                raise FloatingPointError("Nonfinite PPO parameters after optimizer step")
    n = sum(len(r["generated_ids"]) for r in rollouts)
    return {"loss": loss.detach().item(), "policy_loss": actor_loss.detach().item(), "value_mse": value_mse.detach().item(),
            "ratio_outside_clip_fraction": outside / n, "surrogate_clipped_fraction": active / n,
            "actor_gradient_l2": actor_grad, "critic_gradient_l2": critic_grad, "actor_before_sha256": actor_before,
            "critic_before_sha256": critic_before, "actor_after_sha256": lm.weights_sha256(actor),
            "critic_after_sha256": critic_sha256(critic), "updated": optimizer is not None, "predictions": predictions}


def run_ppo(actor, critic, tasks, *, seed, rounds, batch_size, update_epochs, temperature, max_new_tokens,
            learning_rate, clip, value_coefficient, update=True, samples_per_prompt=1, on_round=None,
            reward_config=None, experiment_id=None):
    """One behavior snapshot per round, frozen old probabilities/advantages across full-batch PPO epochs."""
    import torch

    if (any(type(n) is not int or n < 1 for n in (rounds, batch_size, update_epochs, max_new_tokens, samples_per_prompt))
            or type(seed) is not int or not 0 <= seed < 2**63 or type(update) is not bool
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                   for v in (temperature, learning_rate, clip, value_coefficient))
            or clip >= 1 or (on_round is not None and not callable(on_round))):
        raise ValueError("Invalid PPO sampling, clipping or training configuration")
    cfg = actor.config
    if ((cfg.vocab_size, cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id) != (lm.VOCAB_SIZE, lm.PAD, lm.BOS, lm.EOS)
            or not isinstance(critic, torch.nn.Linear) or (critic.in_features, critic.out_features) != (cfg.n_embd, 1)
            or any(p.device.type != "cpu" for model in (actor, critic) for p in model.parameters())):
        raise ValueError("Expected a CPU counter GPT-2 with a compatible scalar value head")
    tasks = list(tasks)
    if (len(tasks) < batch_size or any(not isinstance(t, dict) or t.get("split") != "TRAIN" or "target" in t
            or not isinstance(t.get("task_id"), str) or not t["task_id"] or not isinstance(t.get("input"), str)
            or not t["input"] or not isinstance(t.get("metadata"), dict) for t in tasks)
            or len({t["task_id"] for t in tasks}) != len(tasks)):
        raise ValueError("Supply distinct TRAIN prompts and environment state, without supervised targets")
    for t in tasks:
        start, goal = t["metadata"].get("initial"), t["metadata"].get("goal")
        if (type(start) is not int or type(goal) is not int or abs(goal - start) != 1
                or len(lm.prefix_ids(t["input"])) + max_new_tokens - 1 > cfg.n_positions):
            raise ValueError("Invalid initial state, goal or context budget")
    actor.eval()
    critic.eval()
    optimizer = torch.optim.AdamW([*actor.parameters(), *critic.parameters()], lr=learning_rate, weight_decay=0.) if update else None
    records = []
    with lm.cpu_session():
        for index in range(rounds):
            number = index + 1
            behavior_hash, value_hash = lm.weights_sha256(actor), critic_sha256(critic)
            with torch.no_grad():
                samples = [_sample(actor, critic, tasks[(index * batch_size + i) % len(tasks)], seed, number, member,
                                   behavior_hash, temperature, max_new_tokens, reward_config, experiment_id)
                           for i in range(batch_size) for member in range(samples_per_prompt)]
            epochs = []
            for epoch in range(1, update_epochs + 1):
                result = _epoch(actor, critic, samples, behavior_hash, optimizer, temperature, clip, value_coefficient)
                epochs.append({"epoch": epoch, **result})
            record = {"round": number, "actor_before_sha256": behavior_hash, "critic_before_sha256": value_hash,
                      "actor_after_sha256": epochs[-1]["actor_after_sha256"], "critic_after_sha256": epochs[-1]["critic_after_sha256"],
                      "tokenizer_sha256": CODEC_SHA256, "temperature": temperature, "rollouts": samples, "epochs": epochs,
                      "sampled_tokens": sum(len(r["generated_ids"]) for r in samples), "optimizer_steps": sum(e["updated"] for e in epochs)}
            records.append(record)
            if on_round is not None:
                on_round(record)
    return records
