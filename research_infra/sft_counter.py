"""Balanced, held-out counter tasks and execution-based evaluation for CPU SFT."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import re
from time import perf_counter

from .evaluation import evaluate, evaluate_groups
from .replay import CounterTools, SFT_COUNTER_COMMANDS
from .sft_lm import decode_generated, prefix_ids, target_ids
from .trajectory import Episode, Step


def make_corpus(train_initials, eval_initials):
    """Split by initial state before generating the two equal-length instructions."""
    train, heldout = list(train_initials), list(eval_initials)
    values = train + heldout
    if not train or not heldout or any(type(n) is not int or not 0 <= n <= 99 for n in values):
        raise ValueError("Each split requires integer initial states between 0 and 99")
    if len(set(values)) != len(values):
        raise ValueError("Initial states must be unique within and across splits")
    corpus = {"up@v1": [], "down@v1": [], "eval@v1": []}
    for split, initials in (("TRAIN", train), ("VALIDATION", heldout)):
        for initial in initials:
            for direction, verb, delta in (("up", "raise", 1), ("down", "lower", -1)):
                task_id = f"{direction}-{initial:02d}"
                source = "eval@v1" if split == "VALIDATION" else f"{direction}@v1"
                corpus[source].append({
                    "id": task_id, "task_id": task_id, "input": f"{verb} counter from {initial:02d}",
                    "target": f"add {delta:+d}", "data_type": direction, "difficulty": "easy",
                    "quality": 1.0, "split": split, "group_ids": [f"counter-{initial:02d}"],
                    "metadata": {"initial": initial, "goal": initial + delta},
                })
    return corpus, corpus["eval@v1"]


def _execute(env, goal, text, ended, *, over_budget):
    before = env.value
    step = {"step_id": 0, "action_id": "a0", "action": "message", "observation": {"value": before}}
    if over_budget:
        stop = "BUDGET_EXCEEDED"
    elif not ended:
        stop = "MISSING_EOS"
    elif text is None:
        stop = "INVALID_ENCODING"
    else:
        # Exactly one invocation of add is allowed by the task protocol.
        # Preserve a recognized tool selection even when its argument is invalid.
        name = text.partition(" ")[0]
        if not re.fullmatch(r"[a-z_]{1,64}", name):
            stop = "INVALID_COMMAND"
        else:
            step.update(action="tool", tool_name=name, tool_correct=name == "add")
            if name != "add":
                stop = "WRONG_TOOL"
            elif text not in SFT_COUNTER_COMMANDS:
                step["arguments_valid"] = False
                stop = "INVALID_ARGUMENTS"
            else:
                arguments = {"delta": SFT_COUNTER_COMMANDS[text]}
                result = env.call(name, arguments)
                step.update(tool_arguments=arguments, tool_result=result, arguments_valid=True)
                stop = "GOAL_REACHED" if env.value == goal else "GOAL_MISSED"
    success = stop == "GOAL_REACHED"
    step.update(environment_state={"value": env.value}, state_consistent=env.value == goal,
                step_success=success)
    return Step(**step), stop, success


def evaluate_policy(eval_rows, predict, nll, *, run_id, model_name, max_new_tokens, stage="evaluation"):
    """Decode from the prompt alone, then score the observed final state and teacher-forced NLL."""
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("A positive generation budget is required")
    episodes, evidence = [], []
    for row in eval_rows:
        if row["split"] != "VALIDATION" or row["data_type"] not in {"up", "down"}:
            raise ValueError("Counter evaluation accepts only held-out up/down tasks")
        prompt = row["input"]
        started_at = datetime.now(timezone.utc).isoformat()
        started = perf_counter()
        generated, text, ended = predict(prompt, max_new_tokens)
        latency = perf_counter() - started
        ids = list(generated)
        if type(ended) is not bool or (text, ended) != decode_generated(ids):
            raise ValueError("Prediction metadata disagrees with the emitted token IDs")
        condition = prefix_ids(prompt)
        world = CounterTools(row["metadata"]["initial"])
        goal = row["metadata"]["goal"]
        decision_at = datetime.now(timezone.utc).isoformat()
        step, stop, success = _execute(world, goal, text, ended, over_budget=len(ids) > max_new_tokens)
        step.timestamp = decision_at
        # Gold targets reach only this teacher-forced diagnostic, after free decoding.
        loss_sum, count = nll(row)
        if (type(count) is not int or count != len(target_ids(row["target"]))
                or type(loss_sum) not in (int, float) or not math.isfinite(loss_sum) or loss_sum < 0):
            raise ValueError("Invalid sum or supervised-token denominator for counter target NLL")
        ep = Episode(experiment_id=run_id, episode_id=f"{stage}/{row['task_id']}", task_id=row["task_id"],
                     benchmark="sft-counter-v1", model_name=model_name, task_category=row["data_type"],
                     timestamp=started_at, termination_reason=stop, steps=[step], task_success=success, reward=float(success),
                     input_tokens=len(condition), output_tokens=len(ids), cost_usd=0.0, latency_seconds=latency,
                     payload_policy="counter-integers-v1")
        episodes.append(ep)
        evidence.append({
            "episode_id": ep.episode_id, "task_id": ep.task_id, "direction": ep.task_category,
            "prompt": prompt, "input_ids": condition, "generated_ids": ids, "decoded": text,
            "ended_with_eos": ended, "termination_reason": stop, "greedy_latency_seconds": latency,
            "initial": row["metadata"]["initial"],
            "goal": goal, "final_state": world.value, "task_success": success,
            "target": row["target"], "target_nll_sum": loss_sum, "target_token_count": count,
        })
    if not episodes:
        raise ValueError("Held-out tasks cannot be empty")
    scored = evaluate(episodes)
    metrics = {name: item["value"] for name, item in scored.items()}
    metrics["task_count"] = scored["task_success_rate"]["denominator"]
    metrics["target_token_count"] = sum(r["target_token_count"] for r in evidence)
    metrics["target_nll"] = math.fsum(r["target_nll_sum"] for r in evidence) / metrics["target_token_count"]
    for direction in ("up", "down"):
        metrics[f"{direction}_success_rate"] = None
        metrics[f"{direction}_task_count"] = 0
    for group in evaluate_groups(episodes, by=("task_category",)):
        direction = group["group"]["task_category"]
        rate = group["metrics"]["task_success_rate"]
        metrics[f"{direction}_success_rate"] = rate["value"]
        metrics[f"{direction}_task_count"] = rate["denominator"]
    return episodes, evidence, metrics, scored
