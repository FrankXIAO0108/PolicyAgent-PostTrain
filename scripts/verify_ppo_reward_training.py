"""Independently resample and retrain the two frozen CPU counter PPO reward recipes."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "experiments/20261201_dpo_ppo_cpu_v1/verify_numeric.py"
REFERENCE_SHA256 = "13f82351728376afc97d0a89eaaa241a38079d892421f8828560dfa0170b17a6"


def reference_functions():
    if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Original independent PPO reference code changed")
    spec = importlib.util.spec_from_file_location("counter_reference", REFERENCE)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    return ref


def replay_run(ref, actor, path, seed, cfg, weights):
    """The two reward components come only from the independently executed sampled command."""
    params = cfg["ppo"]
    critic = torch.nn.Linear(actor.config.n_embd, 1, device="cpu", dtype=torch.float32).eval()
    with torch.no_grad():
        critic.weight.zero_()
        critic.bias.zero_()
    opt = torch.optim.AdamW([*actor.parameters(), *critic.parameters()], lr=cfg["learning_rate"], weight_decay=0.)
    tasks = [(d, i) for i in cfg["rollout_initials"] for d in ("up", "down")]
    hist, draws, tokens, opt_steps, max_error = Counter(), 0, 0, 0, 0.
    before = ref.confirm_eval(actor, path, cfg, "before")
    updates = ref.lines(path / "updates.jsonl")
    ref.require(len(updates) == params["rounds"], "round count")
    for index, step in enumerate(updates):
        number = index + 1
        policy = ref.weight_hash(actor)
        ref.require(step["actor_before_sha256"] == policy and step["critic_before_sha256"] == ref.weight_hash(critic), "round start")
        batch = []
        for j, row in enumerate(step["rollouts"]):
            task, member = divmod(j, params["samples_per_prompt"])
            direction, initial = tasks[(index * params["batch_size"] + task) % len(tasks)]
            tid = f"{direction}-{initial:02d}"
            prefix, _, goal = ref.make_task(direction, initial)
            source = ["counter-ppo-rollout-v1", seed, number, policy, tid, member]
            rng = int(ref.json_hash(source)[:16], 16) % (2 ** 63)
            ids, _, behavior = ref.draw(actor, prefix, cfg["max_new_tokens"], rng, params["temperature"])
            stop, final = ref.oracle(ids, initial, goal, cfg["max_new_tokens"])
            evidence = {"task_completion": float(stop == "GOAL_REACHED"),
                        "executable_command": float(stop in {"GOAL_REACHED", "GOAL_MISSED"})}
            unit = sum(weights[k] * evidence[k] for k in weights) / sum(weights.values())
            reward = 2 * unit - 1
            ref.require((row["sampling_seed"], row["generated_ids"], row["final_state"], row["reward"])
                        == (rng, ids, final, reward), "sample or assigned reward")
            comp = row["reward_evidence"]["components"]
            ref.require(set(comp) == set(weights) and all(comp[k]["value"] == evidence[k] and comp[k]["weight"] == weights[k]
                                                         for k in weights), "component/source mismatch")
            ref.require(row["token_rewards"] == [0.] * (len(ids) - 1) + [reward] and row["returns"] == [reward] * len(ids),
                        "terminal credit or return")
            with torch.no_grad():
                _, old_v = ref.score_value(actor, critic, prefix, ids, params["temperature"])
                adv = reward - old_v
            torch.testing.assert_close(adv, adv.new_tensor(row["advantages"]), atol=1e-9, rtol=0)
            batch.append((prefix, ids, adv.new_tensor(behavior), adv, reward))
            hist[str(reward)] += 1
            draws += 1
            tokens += len(ids)
        ref.require(len(batch) == params["batch_size"] * params["samples_per_prompt"], "rollout count")
        ref.require(len(step["epochs"]) == params["update_epochs"], "epoch count")
        for epoch in step["epochs"]:
            pg, vf = [], []
            for prefix, ids, old, adv, reward in batch:
                new, values = ref.score_value(actor, critic, prefix, ids, params["temperature"])
                ratio = (new - old).exp()
                pg.append(-torch.minimum(ratio * adv, ratio.clamp(1-params["clip"], 1+params["clip"]) * adv))
                vf.append((values - reward).square())
            loss = torch.cat(pg).mean() + params["value_coefficient"] * torch.cat(vf).mean()
            max_error = max(max_error, ref.assert_close(loss.detach().item(), epoch["loss"], 1e-9))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            opt_steps += 1
            ref.require(ref.weight_hash(actor) == epoch["actor_after_sha256"] and ref.weight_hash(critic) == epoch["critic_after_sha256"],
                        "independently retrained actor/critic mismatch")
    ref.require(ref.weight_hash(ref.load(path / "checkpoint")) == ref.weight_hash(actor), "saved actor")
    return {"rollouts": draws, "sampled_tokens": tokens, "optimizer_steps": opt_steps,
            "signed_rewards": dict(hist), "max_abs_step_loss_error": max_error,
            "final_actor_sha256": ref.weight_hash(actor), "final_critic_sha256": ref.weight_hash(critic),
            "before": before, "after": ref.confirm_eval(actor, path, cfg, "after")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "experiments/20261201_ppo_reward_v1")
    parser.add_argument("--source-study", type=Path, default=ROOT / "experiments/20261130_sft_mixture_cpu")
    parser.add_argument("--write-report", type=Path, help="optional new file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    ref = reference_functions()
    cfg = ref.read(args.archive / "input_config.json")
    comp_path = args.archive / "report/comparison.json"
    comp = ref.read(comp_path)
    ref.require(ref.file_hash(args.source_study / "report/comparison.json") == cfg["source_comparison_sha256"], "source comparison")
    result = {"schema_version": "ppo-reward-independent-check-v1", "config_sha256": ref.file_hash(args.archive / "input_config.json"),
              "comparison_sha256": ref.file_hash(comp_path), "verifier_sha256": ref.file_hash(Path(__file__)),
              "reference_verifier_sha256": REFERENCE_SHA256, "runs": []}
    for run in comp["runs"]:
        path = args.archive / "runs" / run["run_id"]
        ref.audit_run(path, run["result_sha256"])
        source = comp["design"]["controls"]["model"]["student_by_seed"][str(run["seed"])]["student"]
        origin = args.source_study / "runs" / source["run_id"]
        ref.audit_run(origin, source["result_sha256"])
        actor = ref.load(origin / "checkpoint")
        ref.require(ref.weight_hash(actor) == source["weights_sha256"], "initial actor")
        check = replay_run(ref, actor, path, run["seed"], cfg, cfg["recipes"][run["variant"]]["weights"])
        result["runs"].append({"run_id": run["run_id"], "variant": run["variant"], "seed": run["seed"], **check})
    if args.write_report:
        with args.write_report.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({k: sum(r[k] for r in result["runs"]) for k in ("rollouts", "sampled_tokens", "optimizer_steps")}))


if __name__ == "__main__":
    main()
