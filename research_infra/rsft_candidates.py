"""Sample raw counter actions independently and select them by observed execution."""
import math

from contracts.json_io import canonical_json_sha256
from . import sft_lm as lm
from .credit import Token, token_prefix_hashes
from .replay import CounterTools
from .sft_counter import _execute
from .sft_token_evidence import CODEC_SHA256
from .training import RSFT, Rollout, evaluate_objective


def _draw(model, input_ids, generator, temperature, budget):
    import torch

    emitted, model_scores, sampler_scores = [], [], []
    for _ in range(budget):
        ids = torch.tensor([input_ids + emitted], dtype=torch.long, device="cpu")
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1].double()
        if logits.shape != (lm.VOCAB_SIZE,):
            raise ValueError("Expected full counter vocabulary logits")
        logp = logits.log_softmax(-1)
        sampler = (logits / temperature).log_softmax(-1)
        if not torch.isfinite(logp).all() or not torch.isfinite(sampler).all():
            raise FloatingPointError("Nonfinite categorical distribution")
        selected = int(torch.multinomial(sampler.exp(), 1, generator=generator).item())
        emitted.append(selected)
        model_scores.append(float(logp[selected]))
        sampler_scores.append(float(sampler[selected]))
        if selected == lm.EOS:
            break
    return emitted, model_scores, sampler_scores


def _group(model, model_hash, task, seed, group_size, temperature, budget):
    import torch

    task_id, prompt = task["task_id"], task["input"]
    initial, goal = task["metadata"]["initial"], task["metadata"]["goal"]
    prefix = lm.prefix_ids(prompt)
    prompt_hash = canonical_json_sha256(prefix)
    records, rollouts, eligible = [], [], []
    for member in range(group_size):
        identifier = f"{task_id}/sample-{member}"
        fingerprint = canonical_json_sha256([seed, task_id, member])
        sampling_seed = int(fingerprint[:16], 16) & ((1 << 63) - 1)
        generator = torch.Generator(device="cpu").manual_seed(sampling_seed)
        emitted, model_logp, sampling_logp = _draw(model, prefix, generator, temperature, budget)
        text, ended = lm.decode_generated(emitted)
        env = CounterTools(initial)
        step, stop, success = _execute(env, goal, text, ended, over_budget=False)
        if success:
            if not ended or text is None or lm.target_ids(text) != emitted:
                raise ValueError("Successful action has no lossless, EOS-terminated training target")
            eligible.append(identifier)
        record = {"candidate_id": identifier, "episode_id": identifier, "action_id": step.action_id,
                  "task_id": task_id, "input": prompt, "initial": initial,
                  "goal": goal, "model_sha256": model_hash, "member": member, "sampling_seed": sampling_seed,
                  "input_ids": prefix, "generated_ids": emitted, "decoded": text, "ended_with_eos": ended,
                  "termination_reason": stop, "task_success": success, "reward": float(success),
                  "model_logprobs": model_logp, "sampling_logprobs": sampling_logp,
                  "step": step.model_dump(), "final_state": env.value}
        records.append(record)
        tokens = tuple(Token(identifier, step.step_id, step.action_id, pos, token, True, "counter categorical sampling",
                             logprob=model_logp[pos], sources={"logprob": "untempered LM forward on sampled prefix"},
                             score_models={"logprob": model_hash}, tokenizer_sha256=CODEC_SHA256, prefix_sha256=prefix_hash)
                       for pos, (token, prefix_hash) in enumerate(zip(emitted, token_prefix_hashes(prefix, emitted), strict=True)))
        rollouts.append(Rollout(task_id, prompt_hash, model_hash, tokens, reward=record["reward"],
                                prompt_token_ids=tuple(prefix), tokenizer_sha256=CODEC_SHA256))
    decision = evaluate_objective(RSFT(tuple(rollouts), threshold=1.0))
    if decision["retained"] != eligible:
        raise ValueError("RSFT adapter selection disagrees with successful executions")
    return {"task_id": task_id, "input": prompt, "initial": initial, "goal": goal, "model_sha256": model_hash,
            "source_seed": seed, "temperature": temperature, "tokenizer_sha256": CODEC_SHA256,
            "retained_ids": decision["retained"], "retained_token_nll": decision["loss"], "candidates": records}


def sample_groups(model, tasks, *, seed, group_size, temperature, max_new_tokens, on_group=None):
    """One CPU categorical stream per (seed, task_id, member); targets never enter generation."""
    import torch

    if (type(seed) is not int or not 0 <= seed < 2**63 or type(group_size) is not int or group_size < 2
            or type(max_new_tokens) is not int or max_new_tokens < 1 or type(temperature) not in (int, float)
            or not math.isfinite(temperature) or temperature <= 0 or (on_group is not None and not callable(on_group))):
        raise ValueError("Supply a valid seed, positive temperature, budget and at least two group members")
    tasks = list(tasks)
    if not tasks:
        raise ValueError("No training prompts")
    seen = set()
    for task in tasks:
        if (not isinstance(task, dict) or task.get("split") != "TRAIN" or not isinstance(task.get("task_id"), str)
                or not task["task_id"].strip() or task["task_id"] in seen or not isinstance(task.get("input"), str)
                or not task["input"].strip() or not isinstance(task.get("metadata"), dict)):
            raise ValueError("Expected distinct training tasks with prompt and counter metadata")
        initial, goal = task["metadata"].get("initial"), task["metadata"].get("goal")
        if type(initial) is not int or type(goal) is not int or abs(goal - initial) != 1:
            raise ValueError("Expected a counter goal one unit from the initial state")
        if len(lm.prefix_ids(task["input"])) + max_new_tokens - 1 > model.config.n_positions:
            raise ValueError("Sampling budget exceeds model context")
        seen.add(task["task_id"])
    cfg = model.config
    if ((cfg.vocab_size, cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id)
            != (lm.VOCAB_SIZE, lm.PAD, lm.BOS, lm.EOS) or any(p.device.type != "cpu" for p in model.parameters())):
        raise ValueError("Expected an exact counter byte-codec CPU policy")
    model_hash = lm.weights_sha256(model)
    groups = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode(), lm.cpu_session():
            for task in tasks:
                group = _group(model, model_hash, task, seed, group_size, temperature, max_new_tokens)
                groups.append(group)
                if on_group is not None:
                    on_group(group)
    finally:
        model.train(was_training)
    if lm.weights_sha256(model) != model_hash:
        raise ValueError("Frozen sampler changed during candidate generation")
    return groups
