"""Reproduce the DPO/PPO counter experiment independently with the archived CPU dependency versions.

The default verifies the experiment, prints outcomes, and writes no file.
Use --write-report NEW_PATH to serialize the numeric audit to a new location.
"""

import argparse
from importlib.metadata import version
import json
import hashlib
import re
import random
import tarfile
from pathlib import Path
from collections import Counter
import torch
from torch.nn import functional as F
from transformers import GPT2LMHeadModel


def read(p):
    return json.loads(Path(p).read_bytes())


def lines(p):
    return [json.loads(line) for line in Path(p).read_bytes().splitlines() if line.strip()]


def file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def canon(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def json_hash(x):
    return hashlib.sha256(canon(x)).hexdigest()


def weight_hash(model):
    d = hashlib.sha256()
    for name, buf in sorted(model.state_dict().items()):
        a = buf.detach().cpu().contiguous().numpy()
        d.update(f"{name}|{a.dtype}|{a.shape}\n".encode())
        d.update(a.tobytes())
    return d.hexdigest()


def load(p):
    return GPT2LMHeadModel.from_pretrained(p, local_files_only=True, use_safetensors=True).cpu().eval()


def tensor(x):
    return torch.tensor(x, dtype=torch.long, device="cpu")


def require(x, msg):
    if not x:
        raise AssertionError(msg)


def assert_close(x, y, tol=1e-8):
    err = abs(float(x) - float(y))
    require(err <= tol, f"error {err} for {x} {y}")
    return err


def lp_tensor(model, prefix, ids, temp=1.0):
    xx = tensor([prefix + ids[:-1]])
    logits = model(input_ids=xx, attention_mask=torch.ones_like(xx), use_cache=False).logits[
        0, len(prefix) - 1 :
    ]
    return (logits.double() / temp).log_softmax(-1).gather(-1, tensor(ids).unsqueeze(-1)).squeeze(-1)


def argmax(model, prefix, budget):
    sampled = []
    with torch.no_grad():
        for _ in range(budget):
            x = tensor([prefix + sampled])
            next = int(
                model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, -1].argmax()
            )
            sampled.append(next)
            if next == 259:
                break
    return sampled


def draw(model, prefix, budget, sample_seed, T):
    sampled = []
    raw = []
    sam = []
    gen = torch.Generator(device="cpu").manual_seed(sample_seed)
    with torch.no_grad():
        for _ in range(budget):
            x = tensor([prefix + sampled])
            logits = (
                model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, -1].double()
            )
            lp = logits.log_softmax(-1)
            tempered = (logits / T).log_softmax(-1)
            token = int(torch.multinomial(tempered.exp(), 1, generator=gen).item())
            sampled.append(token)
            raw.append(float(lp[token]))
            sam.append(float(tempered[token]))
            if token == 259:
                break
    return sampled, raw, sam


def decode(ids):
    s = ids[:-1] if ids and ids[-1] == 259 else ids
    try:
        return bytes(s).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None


def oracle(ids, i, goal, budget):
    text = decode(ids)
    state = i
    if len(ids) > budget:
        why = "BUDGET_EXCEEDED"
    elif not ids or ids[-1] != 259:
        why = "MISSING_EOS"
    elif text is None:
        why = "INVALID_ENCODING"
    elif not re.fullmatch("[a-z_]{1,64}", text.partition(" ")[0]):
        why = "INVALID_COMMAND"
    elif text.partition(" ")[0] != "add":
        why = "WRONG_TOOL"
    elif text not in ("add +1", "add -1"):
        why = "INVALID_ARGUMENTS"
    else:
        state += int(text.split()[-1])
        why = "GOAL_REACHED" if state == goal else "GOAL_MISSED"
    return why, state


def make_task(direction, init):
    delta = 1 if direction == "up" else -1
    prompt = f"{'raise' if delta == 1 else 'lower'} counter from {init:02d}"
    ids = [257, *prompt.encode(), 258]
    target = [*f"add {delta:+d}".encode(), 259]
    return ids, target, init + delta


def confirm_eval(model, path, cfg, stage):
    info = read(path / f"{stage}.json")
    recs = info["predictions"]
    eps = lines(path / f"{stage}.jsonl")
    correct = Counter()
    nll_err = 0
    target_nll = 0.0
    target_tokens = 0
    predictions = Counter()
    m = cfg["max_new_tokens"]
    require(weight_hash(model) == info["model_sha256"], "eval model")
    expected = [f"{d}-{i:02d}" for i in cfg["eval_initials"] for d in ("up", "down")]
    require([p["task_id"] for p in recs] == expected and [p["task_id"] for p in eps] == expected, "eval tasks")
    for row, ep in zip(recs, eps):
        d, i = row["task_id"].split("-")
        i = int(i)
        prefix, target, goal = make_task(d, i)
        generated = argmax(model, prefix, m)
        why, state = oracle(generated, i, goal, m)
        success = why == "GOAL_REACHED"
        require(
            row["input_ids"] == prefix
            and generated == row["generated_ids"]
            and row["decoded"] == decode(generated),
            "eval generation",
        )
        require(
            (
                row["goal"],
                row["final_state"],
                row["task_success"],
                row["termination_reason"],
                ep["task_success"],
            )
            == (goal, state, success, why, success),
            "eval state",
        )
        with torch.no_grad():
            s = -float(lp_tensor(model, prefix, target).sum())
        nll_err = max(nll_err, assert_close(row["target_nll_sum"], s, 1e-5))
        target_nll += s
        target_tokens += len(target)
        correct[d] += int(success)
        predictions[str(decode(generated))] += 1
    assert_close(info["metrics"]["target_nll"], target_nll / target_tokens, 1e-6)
    return {
        "tasks": len(recs),
        "up_correct": correct["up"],
        "down_correct": correct["down"],
        "emitted_command_counts": dict(predictions),
        "max_abs_nll_error": nll_err,
    }


def source_models(cfg, root):
    p = root / str(cfg["source_study"]).removeprefix("../")
    rep = p / "report/comparison.json"
    require(file_hash(rep) == cfg["source_comparison_sha256"], "bound SFT")
    result = {}
    for r in read(rep)["runs"]:
        if r["variant"] == cfg["student_variant"]:
            base = p / "runs" / r["run_id"]
            result[r["seed"]] = base / "checkpoint"
            audit_run(base, r["result_sha256"])
    return result


def audit_run(path, expected):
    run = read(path / "result.json")
    manifest = read(path / "manifest.json")
    require(
        file_hash(path / "manifest.json") == run["manifest_sha256"] and run["result_sha256"] == expected,
        "run vs manifest binding",
    )
    require(json_hash({k: v for k, v in run.items() if k != "result_sha256"}) == expected, "run self binding")
    for name, h in run["artifacts"].items():
        require(file_hash(path / name) == h, "artifact hash " + name)
    require(json_hash(manifest["config"]) == manifest["config_sha256"], "run config hash")
    return run


def dpo_inputs(cfg, seed, root):
    base = root / str(cfg["pool_study"]).removeprefix("../")
    prep = read(base / "preparation.json")
    pool = base / prep["bindings"][str(seed)]["file"]
    require(file_hash(pool) == prep["bindings"][str(seed)]["sha256"], "pool digest")
    require(
        file_hash(base / "training/report/comparison.json") == cfg["pool_comparison_sha256"], "pool comparison"
    )
    out = []
    stops = Counter()
    for g in lines(pool):
        w = []
        rejected = []
        for a in g["candidates"]:
            why, final = oracle(a["generated_ids"], g["initial"], g["goal"], cfg["max_new_tokens"])
            stops[why] += 1
            require(
                why == a["termination_reason"]
                and final == a["final_state"]
                and a["reward"] == float(why == "GOAL_REACHED"),
                "source oracle",
            )
            require(a["input_ids"] == [257, *g["input"].encode(), 258], "source prefix")
            if why == "GOAL_REACHED":
                w.append(a)
            if why == "GOAL_MISSED":
                rejected.append(a)
        if w and rejected:
            require(
                len({tuple(r["generated_ids"]) for r in w})
                == len({tuple(r["generated_ids"]) for r in rejected})
                == 1,
                "one unique command per side",
            )
            out.append(
                (
                    g["task_id"],
                    w[0],
                    rejected[0],
                    [r["candidate_id"] for r in w],
                    [r["candidate_id"] for r in rejected],
                )
            )
    out.sort(key=lambda e: e[0])
    pair_list = random.Random(seed).sample(out, cfg["dpo"]["pair_budget"])
    return pair_list, stops


def dpo_scores(m, g, b):
    context = g["input_ids"]
    full = tensor([context + g["generated_ids"][:-1], context + b["generated_ids"][:-1]])
    all_logits = m(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits[
        :, len(context) - 1 :, :
    ]
    ix = tensor([g["generated_ids"], b["generated_ids"]]).unsqueeze(-1)
    return all_logits.to(torch.float64).log_softmax(-1).gather(2, ix).squeeze(-1)


def dpo_train(model, ref, seed, cfg, steps, root):
    pair_list, stops = dpo_inputs(cfg, seed, root)
    spec = cfg["dpo"]
    idx = 0
    pair_exposures = target_exposures = 0
    maxscore = maxloss = 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=0.0)
    ref.requires_grad_(False)
    with torch.no_grad():
        rs = [dpo_scores(ref, p[1], p[2]) for p in pair_list]
    for _ in range(spec["epochs"]):
        for i in range(0, len(pair_list), spec["batch_size"]):
            row = steps[idx]
            idx += 1
            require(weight_hash(model) == row["student_before_sha256"], "DPO starting actor hash")
            checks = []
            for j, (task, w, rejected, chosen_ids, rejected_ids) in enumerate(
                pair_list[i : i + spec["batch_size"]]
            ):
                scores = dpo_scores(model, w, rejected)
                r = rs[i + j]
                pair = row["pairs"][j]
                selected = [w, rejected]
                delta = (scores - r).sum(-1)
                scaled = spec["beta"] * (delta[0] - delta[1])
                checks.append(-F.logsigmoid(scaled))
                for k, key in enumerate(("chosen", "rejected")):
                    rec = pair[key]
                    cand = selected[k]
                    require(
                        cand["candidate_id"] == rec["candidate_id"]
                        and cand["generated_ids"] == rec["generated_ids"],
                        "DPO archived pair target",
                    )
                    current = scores[k].detach().tolist()
                    frozen = r[k].tolist()
                    for a, b in zip(current, rec["policy_logprobs"], strict=True):
                        maxscore = max(maxscore, assert_close(a, b, 1e-6))
                    for a, b in zip(frozen, rec["reference_logprobs"], strict=True):
                        maxscore = max(maxscore, assert_close(a, b, 1e-6))
                    target_exposures += len(current)
                pair_exposures += 1
            loss = torch.stack(checks).mean()
            maxloss = max(maxloss, assert_close(float(loss.detach()), row["loss"], 1e-8))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            require(weight_hash(model) == row["student_after_sha256"], "DPO trained actor hash")
    require(idx == len(steps), "DPO update count")
    return {
        "updates": idx,
        "pairs_per_epoch": len(pair_list),
        "actual_pair_exposures": pair_exposures,
        "chosen_rejected_action_tokens": target_exposures,
        "source_outcomes": dict(stops),
        "max_abs_loss_error": maxloss,
        "max_abs_chosen_logprob_error": maxscore,
        "teacher_remained_initial": weight_hash(ref),
        "final_actor_sha256": weight_hash(model),
    }


def score_value(actor, critic, prefix, emitted, T):
    x = tensor([prefix + emitted[:-1]])
    out = actor(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, output_hidden_states=True)
    start = len(prefix) - 1
    scores = (
        (out.logits[0, start:].double() / T).log_softmax(-1).gather(-1, tensor(emitted)[:, None]).squeeze(-1)
    )
    values = critic(out.hidden_states[-1][0, start:]).view(-1).double()
    return scores, values


def ppo_train(model, seed, cfg, rounds, path):
    spec = cfg["ppo"]
    T = spec["temperature"]
    clip = spec["clip"]
    coef = spec["value_coefficient"]
    critic = torch.nn.Linear(model.config.n_embd, 1, device="cpu", dtype=torch.float32).eval()
    with torch.no_grad():
        critic.weight.zero_()
        critic.bias.zero_()
    opt = torch.optim.AdamW(
        [*model.parameters(), *critic.parameters()], lr=cfg["learning_rate"], weight_decay=0.0
    )
    tasks = [(d, i) for i in cfg["rollout_initials"] for d in ("up", "down")]
    loss_err = score_err = val_err = 0.0
    clip_active = 0
    out_of_band = 0
    fresh_tokens = token_exposures = 0
    positive = negative = nsamples = 0
    initialcritic = weight_hash(critic)
    for round_index, r in enumerate(rounds):
        number = round_index + 1
        actorhash = weight_hash(model)
        require(
            r["round"] == number
            and actorhash == r["actor_before_sha256"]
            and weight_hash(critic) == r["critic_before_sha256"],
            "PPO round before",
        )
        samples = []
        j = 0
        roundtokens = 0
        for i in range(spec["batch_size"]):
            direction, state = tasks[(round_index * spec["batch_size"] + i) % len(tasks)]
            task = f"{direction}-{state:02d}"
            prefix, target, goal = make_task(direction, state)
            for member in range(spec["samples_per_prompt"]):
                row = r["rollouts"][j]
                j += 1
                sample_seed = int(
                    json_hash(["counter-ppo-rollout-v1", seed, number, actorhash, task, member])[:16], 16
                ) % (2**63)
                ids, raw_model_logprobs, old_logprobs = draw(
                    model, prefix, cfg["max_new_tokens"], sample_seed, T
                )
                reason, final = oracle(ids, state, goal, cfg["max_new_tokens"])
                reward = 1.0 if reason == "GOAL_REACHED" else -1.0
                require(
                    (
                        row["sampling_seed"],
                        row["task_id"],
                        row["member"],
                        row["prompt_ids"],
                        row["generated_ids"],
                        row["termination_reason"],
                        row["final_state"],
                        row["reward"],
                    )
                    == (sample_seed, task, member, prefix, ids, reason, final, reward),
                    "PPO fresh rollout",
                )
                require(
                    row["mask"] == [False] * len(prefix) + [True] * len(ids)
                    and row["token_rewards"] == [0.0] * (len(ids) - 1) + [reward],
                    "PPO mask/reward",
                )
                require(
                    row["prefix_sha256"] == [json_hash(prefix + ids[:k]).upper() for k in range(len(ids))],
                    "PPO prefix binding",
                )
                with torch.no_grad():
                    _, oldvals = score_value(model, critic, prefix, ids, T)
                adv = reward - oldvals
                returns = torch.full_like(oldvals, reward)
                for obs, rec in (
                    (raw_model_logprobs, row["model_logprobs"]),
                    (old_logprobs, row["old_logprobs"]),
                    (oldvals.tolist(), row["old_values"]),
                    (adv.tolist(), row["advantages"]),
                    (returns.tolist(), row["returns"]),
                ):
                    score_err = max(
                        score_err, max(assert_close(a, b, 5e-6) for a, b in zip(obs, rec, strict=True))
                    )
                samples.append((prefix, ids, torch.tensor(old_logprobs, dtype=torch.float64), returns, adv))
                roundtokens += len(ids)
                positive += reward == 1.0
                negative += reward == -1.0
                nsamples += 1
        require(roundtokens == r["sampled_tokens"] and j == len(r["rollouts"]), "PPO token denominator")
        fresh_tokens += roundtokens
        for epoch, log in enumerate(r["epochs"], start=1):
            require(
                epoch == log["epoch"]
                and weight_hash(model) == log["actor_before_sha256"]
                and weight_hash(critic) == log["critic_before_sha256"],
                "PPO epoch state",
            )
            policies = []
            squared = []
            outside_count = active_count = 0
            for (prefix, ids, old, returns, adv), pred in zip(samples, log["predictions"], strict=True):
                new, val = score_value(model, critic, prefix, ids, T)
                rat = torch.exp(new - old)
                raw = rat * adv
                clipped = rat.clamp(1 - clip, 1 + clip) * adv
                policies.append(-torch.minimum(raw, clipped))
                squared.append((val - returns).square())
                outside_count += int(((rat < 1 - clip) | (rat > 1 + clip)).sum())
                active_count += int((raw > clipped).sum())
                for obs, rec in ((new, pred["logprobs"]), (val, pred["values"]), (rat, pred["ratios"])):
                    val_err = max(
                        val_err,
                        max(assert_close(a, b, 1e-8) for a, b in zip(obs.detach().tolist(), rec, strict=True)),
                    )
            policy = torch.cat(policies).mean()
            mse = torch.cat(squared).mean()
            loss = policy + coef * mse
            clip_active += active_count
            out_of_band += outside_count
            token_exposures += roundtokens
            for a, b in (
                (policy.detach().item(), log["policy_loss"]),
                (mse.detach().item(), log["value_mse"]),
                (loss.detach().item(), log["loss"]),
                (outside_count / roundtokens, log["ratio_outside_clip_fraction"]),
                (active_count / roundtokens, log["surrogate_clipped_fraction"]),
            ):
                loss_err = max(loss_err, assert_close(a, b, 1e-8))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            require(
                (weight_hash(model), weight_hash(critic))
                == (log["actor_after_sha256"], log["critic_after_sha256"]),
                "PPO reconstructed update",
            )
        require(
            (weight_hash(model), weight_hash(critic)) == (r["actor_after_sha256"], r["critic_after_sha256"]),
            "PPO end round",
        )
    critic_files = list(path.rglob("*critic*.safetensors"))
    require(len(critic_files) == 1, "Saved critic")
    from safetensors import safe_open

    with safe_open(str(critic_files[0]), framework="pt", device="cpu") as h:
        require(
            h.metadata()["actor_sha256"] == weight_hash(model)
            and h.metadata()["critic_sha256"] == weight_hash(critic)
            and set(h.keys()) == set(critic.state_dict()),
            "critic metadata",
        )
        for key, w in critic.state_dict().items():
            require(torch.equal(w, h.get_tensor(key)), "critic stored tensor")
    return {
        "rounds": len(rounds),
        "epoch_updates": len(rounds) * spec["update_epochs"],
        "fresh_samples": nsamples,
        "positive_reward_rollouts": positive,
        "negative_reward_rollouts": negative,
        "fresh_emitted_tokens": fresh_tokens,
        "reused_token_exposures": token_exposures,
        "ratio_outside_band_count": out_of_band,
        "surrogate_clipped_count": clip_active,
        "max_abs_round_score_error": score_err,
        "max_abs_epoch_score_error": val_err,
        "max_abs_loss_error": loss_err,
        "critic_initial_sha256": initialcritic,
        "critic_final_sha256": weight_hash(critic),
        "final_actor_sha256": weight_hash(model),
    }


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(
        description="Independently reproduce the fixed December counter DPO and PPO study with CPU PyTorch."
    )
    parser.add_argument("--archive", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--write-report", type=Path, help="Optional new result JSON; existing files are never replaced."
    )
    args = parser.parse_args()
    base = args.archive.resolve()
    root = base.parents[1]
    comparison_path = base / "report/comparison.json"
    report = read(comparison_path)
    cfg = read(base / "input_config.json")
    require(
        file_hash(base / "input_config.json")
        == "c1af003f478662a95661b136d86d5d9172ba74b7f4ce369081587a550bc3440f",
        "predeclared config",
    )
    require(
        set(cfg["eval_initials"]).isdisjoint(
            set(cfg["rollout_initials"])
            | set(range(16))
            | set(range(20, 26))
            | set(range(30, 36))
            | set(range(40, 46))
            | set(range(70, 76))
        ),
        "phase data splits",
    )
    src = report["design"]["source"]
    for package, expected_version in src["packages"].items():
        require(version(package) == expected_version, f"Expected {package} {expected_version}")
    require(file_hash(base / "source_snapshot.tar.gz") == src["source_archive_sha256"], "source tar")
    with tarfile.open(base / "source_snapshot.tar.gz") as tar:
        actual = {m.name: hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar}
        require(actual == src["source_sha256"], "snapshot sources")
    starts = source_models(cfg, root)
    out = {
        "schema_version": "counter-preference-independent-check-v1",
        "scope": "Independent original checkpoint replay using raw PyTorch/Hugging Face forwards, dry execution of signed counter, and AdamW. Rebuild the archived DPO clean-pair training input and fresh PPO categorical behavior/value samples; regenerate before and after holdout predictions. Timing excluded.",
        "input_config_sha256": file_hash(base / "input_config.json"),
        "comparison_sha256": file_hash(comparison_path),
        "source_archive_sha256": file_hash(base / "source_snapshot.tar.gz"),
        "verified_source_files": len(actual),
        "source_comparison_sha256": cfg["source_comparison_sha256"],
        "source_pool_comparison_sha256": cfg["pool_comparison_sha256"],
        "packages": src["packages"],
        "tolerances": {
            "weights": "exact SHA-256",
            "eval_nll_sum_abs": 1e-5,
            "eval_pooled_mean_nll_abs": 1e-6,
            "sampled_ids_execution_and_seed": "exact",
            "per_step_loss_abs": 1e-8,
        },
        "runs": [],
    }
    require(
        len(report["runs"]) == len(cfg["seeds"]) * 3
        and set((r["variant"], r["seed"]) for r in report["runs"])
        == {(v, s) for v in ("frozen_student", "dpo", "ppo") for s in cfg["seeds"]},
        "complete matched design",
    )
    for r in sorted(report["runs"], key=lambda v: (v["seed"], v["variant"])):
        seed = r["seed"]
        variant = r["variant"]
        run_dir = base / "runs" / r["run_id"]
        result = audit_run(run_dir, r["result_sha256"])
        log = read(run_dir / "training.json")
        actor = load(starts[seed])
        initial = weight_hash(actor)
        require(initial == log["initial_actor_sha256"], "source")
        before = confirm_eval(actor, run_dir, cfg, "before")
        metrics = result["metrics"]
        if variant == "dpo":
            pairs, _ = dpo_inputs(cfg, seed, root)
            artifact = read(run_dir / "pairs.json")
            require([p[0] for p in pairs] == artifact["report"]["selected_pair_ids"], "DPO selection")
            for (task, w, rejected, chosen_ids, rejected_ids), item in zip(
                pairs, artifact["pairs"], strict=True
            ):
                require(
                    (item["pair_id"], item["chosen"]["candidate_ids"], item["rejected"]["candidate_ids"])
                    == (task, chosen_ids, rejected_ids),
                    "DPO full duplicate lineage",
                )
            rr = dpo_train(actor, load(starts[seed]), seed, cfg, lines(run_dir / "updates.jsonl"), root)
            require(
                rr["actual_pair_exposures"] == cfg["dpo"]["epochs"] * cfg["dpo"]["pair_budget"]
                and rr["updates"] == metrics["optimizer_steps"]
                and rr["chosen_rejected_action_tokens"] == metrics["optimizer_response_token_exposures"],
                "DPO budgets",
            )
        elif variant == "ppo":
            rr = ppo_train(actor, seed, cfg, lines(run_dir / "updates.jsonl"), run_dir)
            require(
                rr["fresh_samples"] == metrics["fresh_rollouts"]
                and rr["fresh_emitted_tokens"] == metrics["fresh_generated_tokens"]
                and rr["reused_token_exposures"] == metrics["optimizer_response_token_exposures"]
                and rr["epoch_updates"] == metrics["optimizer_steps"],
                "PPO budgets",
            )
        else:
            require(
                metrics["optimizer_steps"] == 0
                and not (run_dir / "updates.jsonl").exists()
                and not (run_dir / "checkpoint").exists(),
                "Frozen baseline",
            )
            rr = {"optimizer_steps": 0, "final_actor_sha256": initial}
        final = weight_hash(actor)
        require(final == log["final_actor_sha256"], "training final version")
        if variant != "frozen_student":
            require(
                weight_hash(load(run_dir / "checkpoint")) == final and initial != final,
                "final saved actor parity",
            )
        after = confirm_eval(actor, run_dir, cfg, "after")
        out["runs"].append(
            {
                "run_id": r["run_id"],
                "result_sha256": r["result_sha256"],
                "seed": seed,
                "variant": variant,
                "initial_actor_sha256": initial,
                "artifact_hashes_checked": len(result["artifacts"]),
                "training": rr,
                "before": before,
                "after": after,
            }
        )
    if args.write_report is not None:
        with args.write_report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
    for r in out["runs"]:
        print(
            r["variant"],
            r["seed"],
            "before/after correct:",
            sum(r["before"][k] for k in ("up_correct", "down_correct")),
            sum(r["after"][k] for k in ("up_correct", "down_correct")),
            "final model",
            r["training"]["final_actor_sha256"],
        )


if __name__ == "__main__":
    main()
