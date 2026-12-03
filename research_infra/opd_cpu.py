"""Full-vocabulary on-policy distillation on fresh greedy CPU counter rollouts."""
import math

from contracts.json_io import canonical_json_sha256
from . import sft_lm as lm
from .credit import Token, token_prefix_hashes
from .sft_token_evidence import CODEC_SHA256
from .teacher import Observation, Prediction
from .training import OPD, Rollout, evaluate_objective


def _check_student(student):
    cfg = student.config
    if (cfg.vocab_size, cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id) != (
            lm.VOCAB_SIZE, lm.PAD, lm.BOS, lm.EOS):
        raise ValueError("Student uses a different vocabulary or byte codec")
    if any(p.device.type != "cpu" for p in student.parameters()):
        raise ValueError("CPU student required")


def _distributions(student, teacher, episode_id, prompt_ids, generated_ids):
    import torch

    if teacher.tokenizer_sha256 != CODEC_SHA256:
        raise ValueError("Teacher uses a different tokenizer")
    scored = teacher.score(episode_id, prompt_ids, generated_ids)
    hashes = token_prefix_hashes(prompt_ids, generated_ids)
    targets = []
    for pos, (token, prefix) in enumerate(zip(generated_ids, hashes, strict=True)):
        key = Prediction(episode_id, pos, token, lm.VOCAB_SIZE, CODEC_SHA256, prefix)
        obs = scored.observe(key)
        if (obs.binding != key or obs.kind != "full_logits" or obs.backend not in {"local", "api"}
                or obs.model_version != teacher.model_version):
            raise ValueError("Wrong teacher, prefix or incomplete vocabulary")
        targets.append(obs)
    ids = torch.tensor([[*prompt_ids, *generated_ids[:-1]]], dtype=torch.long, device="cpu")
    if ids.shape[1] > student.config.n_positions:
        raise ValueError("Completion exceeds student context")
    # Logit at the last prompt position predicts the first generated token.
    logits = student(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, len(prompt_ids) - 1:]
    if logits.shape != (len(generated_ids), lm.VOCAB_SIZE) or not torch.isfinite(logits).all():
        raise ValueError("Invalid student logits")
    log_s = logits.double().log_softmax(dim=-1)
    log_t = log_s.new_tensor([o.logits for o in targets]).log_softmax(dim=-1)
    terms = (log_t.exp() * (log_t - log_s)).sum(dim=-1)
    if not torch.isfinite(terms).all() or (terms < -1e-12).any():
        raise FloatingPointError("Invalid forward KL")
    return terms, targets, logits, log_s, log_t


def score_fixed(student, teacher, *, episode_id, prompt_ids, generated_ids):
    """Measure KL on a supplied, fixed set of causal states, independent of the new argmax."""
    import torch

    _check_student(student)
    student.eval()
    with torch.inference_mode():
        terms, *_ = _distributions(student, teacher, episode_id, prompt_ids, generated_ids)
    return tuple(terms.tolist())


def _rollout(student, teacher, prompt, episode_id, student_version, budget):
    prefix = lm.prefix_ids(prompt["input"])
    emitted, _, ended = lm.predict(student, prompt["input"], budget)
    terms, targets, logits, log_s, log_t = _distributions(student, teacher, episode_id, prefix, emitted)
    if logits.detach().argmax(dim=-1).tolist() != emitted:
        raise ValueError("Generation disagrees with current student argmax on the recorded prefixes")
    tokens, observations, student_logp, teacher_logp = [], [], [], []
    for pos, (obs, token_id) in enumerate(zip(targets, emitted, strict=True)):
        binding = obs.binding
        student_score = Observation(binding, "local", student_version, "full_logits",
                                    logits=tuple(logits[pos].detach().tolist()))
        observations.append((obs, student_score))
        # Re-score the emitted token under the exact, still-current sampling
        # weights. This LM logprob is distinct from deterministic argmax selection.
        sampled_model_logp = log_s[pos, token_id].detach().item()
        tokens.append(Token(episode_id, 0, "a0", pos, token_id, True, "current-student greedy",
                            old_logprob=sampled_model_logp,
                            sources={"old_logprob": "sampling-time LM weights re-scored before any update"},
                            score_models={"old_logprob": student_version}, tokenizer_sha256=CODEC_SHA256,
                            prefix_sha256=binding.prefix_sha256))
        student_logp.append(sampled_model_logp)
        teacher_logp.append(log_t[pos, token_id].item())
    bound = Rollout(prompt["task_id"], canonical_json_sha256(prefix), student_version, tuple(tokens),
                    prompt_token_ids=tuple(prefix), tokenizer_sha256=CODEC_SHA256)
    reference = evaluate_objective(OPD(bound, tuple(observations), student_version))["loss"]
    if not math.isclose(reference, float(terms.detach().mean()), abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError("Differentiable objective disagrees with the OPD adapter")
    record = {"episode_id": episode_id, "step_id": 0, "action_id": "a0", "task_id": prompt["task_id"],
              "prompt_ids": prefix, "generated_ids": emitted, "termination_reason": "EOS" if ended else "TOKEN_BUDGET",
              "mask": [False] * len(prefix) + [True] * len(emitted), "student_sha256": student_version,
              "teacher_sha256": teacher.model_version, "tokenizer_sha256": CODEC_SHA256, "decoder": "deterministic_argmax",
              "causal_prefix_sha256": [t.prefix_sha256 for t in tokens],
              "student_model_logprobs": student_logp, "teacher_model_logprobs": teacher_logp,
              "token_kl": terms.detach().tolist()}
    return record, terms


def run_opd(student, teacher, prompts, *, steps, batch_size, learning_rate, max_new_tokens, update_student, on_step=None):
    """Cycle through defined prompt batches and sample each one at its current policy version."""
    import torch

    _check_student(student)
    if (any(type(n) is not int or n < 1 for n in (steps, batch_size, max_new_tokens))
            or type(update_student) is not bool or type(learning_rate) not in (int, float)
            or not math.isfinite(learning_rate) or learning_rate <= 0 or (on_step is not None and not callable(on_step))):
        raise ValueError("Invalid OPD update configuration")
    prompts = list(prompts)
    if (len(prompts) < batch_size or any(not isinstance(p, dict) or set(p) != {"task_id", "input"}
            or not all(isinstance(v, str) and v.strip() for v in p.values()) for p in prompts)
            or len({p["task_id"] for p in prompts}) != len(prompts)):
        raise ValueError("Each training prompt needs a unique task_id and input only")
    if any(len(lm.prefix_ids(p["input"])) + max_new_tokens - 1 > student.config.n_positions for p in prompts):
        raise ValueError("Generation budget exceeds student context")
    # eval() also allows gradients and leaves the distribution identical to the greedy sampler.
    student.eval()
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=0.) if update_student else None
    teacher_version = teacher.model_version
    rounds = []
    with lm.cpu_session():
        for index in range(steps):
            before = lm.weights_sha256(student)
            example_rows, losses = [], []
            with torch.set_grad_enabled(update_student):
                for i in range(batch_size):
                    prompt = prompts[(index * batch_size + i) % len(prompts)]
                    episode_id = f"round-{index + 1}/{prompt['task_id']}"
                    record, terms = _rollout(student, teacher, prompt, episode_id, before, max_new_tokens)
                    example_rows.append(record)
                    losses.append(terms)
                loss = torch.cat(losses).mean()
                grad_norm = None
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grads = [p.grad for p in student.parameters() if p.grad is not None]
                    grad_norm = torch.stack([g.detach().double().norm() for g in grads]).norm().item()
                    if not math.isfinite(grad_norm):
                        raise FloatingPointError("Nonfinite student gradient")
                    optimizer.step()
            after = lm.weights_sha256(student)
            if teacher.model_version != teacher_version or (not update_student and after != before):
                raise ValueError("Frozen weights changed unexpectedly")
            row = {"step": index + 1, "student_before_sha256": before, "student_after_sha256": after,
                   "teacher_sha256": teacher_version, "loss": loss.detach().item(), "gradient_l2_norm": grad_norm,
                   "updated": update_student, "token_count": sum(len(x["generated_ids"]) for x in example_rows),
                   "rollouts": example_rows}
            rounds.append(row)
            if on_step is not None:
                on_step(row)
    return rounds
