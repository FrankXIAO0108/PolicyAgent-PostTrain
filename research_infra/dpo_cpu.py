"""DPO over opposite, EOS-terminated actions actually executed in one counter task."""
import math
import random

from contracts.json_io import canonical_json_sha256
from contracts.provenance import digest
from . import sft_lm as lm
from .credit import Token, token_prefix_hashes
from .replay import CounterTools
from .rsft_fit import _task, prepare_selection
from .sft_counter import _execute
from .sft_token_evidence import CODEC_SHA256
from .training import DPO, Rollout, evaluate_objective


def _side(candidates):
    sample = candidates[0]
    ids = sample["generated_ids"]
    if any(c["generated_ids"] != ids for c in candidates) or lm.target_ids(sample["decoded"]) != ids:
        raise ValueError("Expected one losslessly encoded counter action per side")
    return {"candidate_id": sample["candidate_id"], "candidate_ids": [c["candidate_id"] for c in candidates],
            "generated_ids": list(ids), "source_model_logprobs": list(sample["model_logprobs"])}


def prepare_pairs(groups, *, seed, pair_budget):
    """One unique pair per prompt. Restored tool outcomes determine both labels."""
    groups = list(groups)
    # The RSFT admission pass already verifies every candidate's execution,
    # origin, RNG stream, emitted tokens, termination, and the recorded verdict.
    source = prepare_selection(groups, seed=seed, train_examples=pair_budget)["report"]
    eligible, counts = [], []
    for g in groups:
        passed, missed, excluded = [], [], []
        for c in g["candidates"]:
            stop = c["termination_reason"]
            if stop == "GOAL_REACHED":
                passed.append(c)
            elif stop == "GOAL_MISSED":
                missed.append(c)
            else:
                excluded.append({"candidate_id": c["candidate_id"], "reason": stop})
        counts.append({"task_id": g["task_id"], "chosen_ids": [c["candidate_id"] for c in passed],
                       "rejected_ids": [c["candidate_id"] for c in missed], "excluded": excluded})
        if passed and missed:
            eligible.append({"pair_id": g["task_id"], "task_id": g["task_id"], "input": g["input"],
                             "input_ids": lm.prefix_ids(g["input"]), "initial": g["initial"], "goal": g["goal"],
                             "chosen": _side(passed), "rejected": _side(missed)})
    ready = len(eligible) >= pair_budget
    ordered = sorted(eligible, key=lambda pair: pair["pair_id"])
    pairs = random.Random(seed).sample(ordered, pair_budget) if ready else []
    return {"pairs": pairs, "report": {
        "ready": ready, "status": "READY" if ready else "INSUFFICIENT_ELIGIBLE", "selection_seed": seed,
        "requested_pairs": pair_budget, "eligible_unique_pairs": len(eligible), "sampled_candidates": source["sampled"],
        "model_sha256": source["model_sha256"], "tokenizer_sha256": CODEC_SHA256,
        "candidate_pool_sha256": source["candidate_pool_sha256"], "group_counts": counts,
        "unpaired_task_ids": [g["task_id"] for g in counts if not g["chosen_ids"] or not g["rejected_ids"]],
        "selected_pair_ids": [p["pair_id"] for p in pairs], "selected_sha256": digest(pairs),
    }}


def _validate_selection(selection):
    pairs, report = selection["pairs"], selection["report"]
    groups = {g["task_id"]: g for g in report["group_counts"]}
    count = sum(bool(g["chosen_ids"]) and bool(g["rejected_ids"]) for g in groups.values())
    budget = report["requested_pairs"]
    if (type(budget) is not int or budget < 1 or report["ready"] is not (count >= budget)
            or report["eligible_unique_pairs"] != count or len(groups) != len(report["group_counts"])
            or len(pairs) != (budget if count >= budget else 0) or report["tokenizer_sha256"] != CODEC_SHA256
            or digest(pairs) != report["selected_sha256"] or [p["pair_id"] for p in pairs] != report["selected_pair_ids"]
            or len(set(report["selected_pair_ids"])) != len(pairs)):
        raise ValueError("DPO selection does not match the fixed budget or its evidence")
    for p in pairs:
        _task(p)
        if p["pair_id"] != p["task_id"] or p["input_ids"] != lm.prefix_ids(p["input"]):
            raise ValueError("Invalid prompt identity or token binding")
        for side, expected in (("chosen", "GOAL_REACHED"), ("rejected", "GOAL_MISSED")):
            c = p[side]
            ids = c["generated_ids"]
            text, ended = lm.decode_generated(ids)
            _, stop, _ = _execute(CounterTools(p["initial"]), p["goal"], text, ended, over_budget=False)
            lineage = groups[p["task_id"]][side + "_ids"]
            if (not lineage or c["candidate_ids"] != lineage or c["candidate_id"] != lineage[0]
                    or not all(cid.startswith(p["task_id"] + "/sample-") for cid in lineage)
                    or stop != expected or not ended or text is None or lm.target_ids(text) != ids):
                raise ValueError("DPO preference side disagrees with source IDs or replayed terminal outcome")
            scores = c["source_model_logprobs"]
            if len(scores) != len(ids) or any(type(v) not in (int, float) or not math.isfinite(v) or v > 0 for v in scores):
                raise ValueError("Invalid original sampled model scores")
        if set(p["chosen"]["candidate_ids"]) & set(p["rejected"]["candidate_ids"]):
            raise ValueError("Chosen and rejected source IDs overlap")


def _sequence_scores(model, pair):
    """Score the two equal-length original command sequences, including EOS."""
    import torch

    prefix = pair["input_ids"]
    targets = [pair[side]["generated_ids"] for side in ("chosen", "rejected")]
    if len(targets[0]) != len(targets[1]) or len(prefix) + len(targets[0]) - 1 > model.config.n_positions:
        raise ValueError("Invalid counter pair length or model context")
    inputs = torch.tensor([prefix + ids[:-1] for ids in targets], dtype=torch.long, device="cpu")
    logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits
    scores = logits[:, len(prefix) - 1:].double().log_softmax(dim=-1)
    chosen_ids = torch.tensor(targets, dtype=torch.long, device="cpu")
    return scores.gather(-1, chosen_ids.unsqueeze(-1)).squeeze(-1)


def _pair_loss(model, pair, reference_scores, policy_hash, reference_hash, beta):
    import torch.nn.functional as functional

    scores = _sequence_scores(model, pair)
    ratios = (scores - reference_scores).sum(dim=1)
    scaled = beta * (ratios[0] - ratios[1])
    loss = -functional.logsigmoid(scaled)
    prompt = pair["input_ids"]
    rollouts = []
    record = {"pair_id": pair["pair_id"], "input_ids": prompt}
    for i, side in enumerate(("chosen", "rejected")):
        c = pair[side]
        emitted = c["generated_ids"]
        policy_logs = scores[i].detach().tolist()
        ref_logs = reference_scores[i].tolist()
        prefixes = list(token_prefix_hashes(prompt, emitted))
        tokens = tuple(Token(c["candidate_id"], 0, "a0", pos, t, True, "frozen counter candidate",
                             logprob=policy_logs[pos], reference_logprob=ref_logs[pos],
                             sources={"logprob": "current student causal forward", "reference_logprob": "frozen reference causal forward"},
                             score_models={"logprob": policy_hash, "reference_logprob": reference_hash},
                             tokenizer_sha256=CODEC_SHA256, prefix_sha256=prefixes[pos],
                             termination_reason="EOS" if pos == len(emitted) - 1 else None) for pos, t in enumerate(emitted))
        rollouts.append(Rollout(pair["task_id"], canonical_json_sha256(prompt), reference_hash, tokens,
                                prompt_token_ids=tuple(prompt), tokenizer_sha256=CODEC_SHA256))
        record[side] = {"candidate_id": c["candidate_id"], "generated_ids": emitted, "policy_logprobs": policy_logs,
                        "reference_logprobs": ref_logs, "prefix_sha256": prefixes}
    reference_value = evaluate_objective(DPO(*rollouts, beta=beta))
    actual = loss.detach().item()
    if not math.isclose(actual, reference_value["loss"], abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError("Differentiable DPO loss disagrees with the objective adapter")
    record.update(loss=actual, scaled_margin=scaled.detach().item(),
                  policy_margin=(scores[0].sum() - scores[1].sum()).detach().item(),
                  reference_margin=(reference_scores[0].sum() - reference_scores[1].sum()).item())
    return loss, record


def run_dpo(student, reference, selection, *, beta, learning_rate, batch_size, epochs, update_student, on_step=None):
    """Differentiate mean pair loss. Log each pre-update batch and both weight digests."""
    import torch

    if (any(type(v) is not int or v < 1 for v in (batch_size, epochs))
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (beta, learning_rate))
            or type(update_student) is not bool or (on_step is not None and not callable(on_step))):
        raise ValueError("Invalid DPO training configuration")
    _validate_selection(selection)
    report = selection["report"]
    if report["requested_pairs"] % batch_size:
        raise ValueError("Pair budget requires complete minibatches")
    for model in (student, reference):
        cfg = model.config
        if ((cfg.vocab_size, cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id) !=
                (lm.VOCAB_SIZE, lm.PAD, lm.BOS, lm.EOS) or any(p.device.type != "cpu" for p in model.parameters())):
            raise ValueError("Expected counter byte-codec CPU models")
    ref_storage = {p.untyped_storage().data_ptr() for p in reference.parameters()}
    if any(p.untyped_storage().data_ptr() in ref_storage for p in student.parameters()):
        raise ValueError("DPO reference and student must own separate weights")
    ref_hash = lm.weights_sha256(reference)
    if lm.weights_sha256(student) != ref_hash or report["model_sha256"] not in (None, ref_hash):
        raise ValueError("Student, reference and source pool must start from the same checkpoint")
    if not report["ready"]:
        return []
    reference.requires_grad_(False).eval()
    student.eval()
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=0.) if update_student else None
    pairs = selection["pairs"]
    rounds = []
    with lm.cpu_session():
        with torch.no_grad():
            fixed = [_sequence_scores(reference, pair) for pair in pairs]
        for pair, ref in zip(pairs, fixed, strict=True):
            for i, side in enumerate(("chosen", "rejected")):
                if any(abs(a - b) > 3e-5 for a, b in zip(ref[i].tolist(), pair[side]["source_model_logprobs"], strict=True)):
                    raise ValueError("Original selected-token probabilities disagree with the frozen checkpoint")
        for epoch in range(epochs):
            for start in range(0, len(pairs), batch_size):
                before = lm.weights_sha256(student)
                with torch.set_grad_enabled(update_student):
                    terms = [_pair_loss(student, pairs[j], fixed[j], before, ref_hash, beta)
                             for j in range(start, start + batch_size)]
                    loss = torch.stack([term for term, _ in terms]).mean()
                    grad_norm = None
                    if optimizer is not None:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norm = torch.stack([p.grad.detach().double().norm() for p in student.parameters()
                                                 if p.grad is not None]).norm().item()
                        if not math.isfinite(grad_norm):
                            raise FloatingPointError("Nonfinite DPO gradient")
                        optimizer.step()
                after = lm.weights_sha256(student)
                if not update_student and before != after:
                    raise ValueError("Frozen DPO control weights changed")
                evidence = [row for _, row in terms]
                result = {"step": len(rounds) + 1, "epoch": epoch + 1, "loss": loss.detach().item(),
                          "gradient_l2_norm": grad_norm, "updated": update_student, "pair_count": len(evidence),
                          "token_count": sum(len(row[s]["generated_ids"]) for row in evidence for s in ("chosen", "rejected")),
                          "student_before_sha256": before, "student_after_sha256": after, "reference_sha256": ref_hash,
                          "pairs": evidence}
                rounds.append(result)
                if on_step is not None:
                    on_step(result)
    if lm.weights_sha256(reference) != ref_hash:
        raise ValueError("Frozen DPO reference changed")
    return rounds
