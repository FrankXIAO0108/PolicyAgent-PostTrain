"""Select executed synthetic counter successes and supervise their original emitted bytes."""
import math
import random
import re

from contracts.provenance import digest
from contracts.json_io import canonical_json_sha256
from . import sft_lm as lm
from .datasets import with_training_consumption
from .replay import CounterTools
from .sft_counter import _execute
from .sft_mixture import _check_consumption
from .sft_token_evidence import CODEC_SHA256
from .tracker import save_json, sha256
from .trajectory import Step


SOURCE = "counter-rsft@v1"


def _task(group):
    match = re.fullmatch(r"(raise|lower) counter from ([0-9]{2})", group["input"])
    if not match:
        raise ValueError("Expected a synthetic counter prompt")
    up = match[1] == "raise"
    direction = "up" if up else "down"
    initial = int(match[2])
    goal = initial + (1 if up else -1)
    if (type(group["initial"]) is not int or type(group["goal"]) is not int
            or (group["initial"], group["goal"], group["task_id"]) != (initial, goal, f"{direction}-{initial:02d}")):
        raise ValueError("Task identity or goal does not match the counter instruction")
    return direction


def _check_candidate(group, c, member):
    fingerprint = canonical_json_sha256([group["source_seed"], group["task_id"], member])
    expected_seed = int(fingerprint[:16], 16) & ((1 << 63) - 1)
    if (any(c[key] != group[key] for key in ("task_id", "input", "initial", "goal", "model_sha256"))
            or type(c["member"]) is not int or c["member"] != member
            or c["candidate_id"] != f"{group['task_id']}/sample-{member}" or c["episode_id"] != c["candidate_id"]
            or type(c["sampling_seed"]) is not int or c["sampling_seed"] != expected_seed):
        raise ValueError("Candidate provenance differs from its sampling group")
    ids = c["generated_ids"]
    if (c["input_ids"] != lm.prefix_ids(group["input"]) or not isinstance(ids, list) or not ids
            or any(type(i) is not int or not 0 <= i < lm.VOCAB_SIZE for i in ids) or lm.EOS in ids[:-1]):
        raise ValueError("Invalid candidate input or emission IDs")
    text, ended = lm.decode_generated(ids)
    if c["decoded"] != text or c["ended_with_eos"] is not ended:
        raise ValueError("Candidate decode differs from its original tokens")
    for field in ("model_logprobs", "sampling_logprobs"):
        if len(c[field]) != len(ids) or any(type(v) not in (int, float) or not math.isfinite(v) or v > 0 for v in c[field]):
            raise ValueError("Missing or invalid sampled token score")
    env = CounterTools(group["initial"])
    step, stop, success = _execute(env, group["goal"], text, ended, over_budget=False)
    actual_step = Step.model_validate(c["step"])
    if (actual_step.model_dump(exclude={"timestamp"}) != step.model_dump(exclude={"timestamp"})
            or c["action_id"] != step.action_id
            or c["termination_reason"] != stop or c["task_success"] is not success
            or type(c["final_state"]) is not int or c["final_state"] != env.value
            or type(c["reward"]) not in (int, float) or c["reward"] != float(success)):
        raise ValueError("Candidate execution evidence or reward does not match its sampled action")
    return success


def prepare_selection(groups, *, seed, train_examples):
    """A group is one prompt. All passing IDs survive in lineage, including duplicates."""
    if type(seed) is not int or type(train_examples) is not int or train_examples < 1:
        raise ValueError("An integer seed and a positive row budget are required")
    groups = list(groups)
    if len({g["task_id"] for g in groups}) != len(groups):
        raise ValueError("Duplicate task in candidate pool")
    models = {g["model_sha256"] for g in groups}
    if len(models) > 1 or any(not re.fullmatch(r"[0-9a-f]{64}", m) for m in models):
        raise ValueError("Expected candidates from one identified source model")
    for group in groups:
        temperature = group["temperature"]
        if (type(group["source_seed"]) is not int or not 0 <= group["source_seed"] < 2**63
                or group["tokenizer_sha256"] != CODEC_SHA256 or type(temperature) not in (int, float)
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("Invalid bound sampling seed, codec or temperature")
    if len({(g["source_seed"], g["temperature"], len(g["candidates"])) for g in groups}) > 1:
        raise ValueError("Inconsistent sampling conditions in a single candidate pool")
    distinct, group_counts = {}, []
    sampled = accepted = 0
    for group in groups:
        direction = _task(group)
        passed, scores, unique_keys = [], [], set()
        candidates = group["candidates"]
        if len(candidates) < 2:
            raise ValueError("Incomplete RSFT candidate group")
        for i, c in enumerate(candidates):
            if not _check_candidate(group, c, i):
                continue
            cid = c["candidate_id"]
            passed.append(cid)
            scores.extend(c["model_logprobs"])
            key = (group["task_id"], tuple(c["generated_ids"]))
            unique_keys.add(key)
            if key not in distinct:
                distinct[key] = {"id": cid, "source": SOURCE, "task_id": group["task_id"],
                                 "split": "TRAIN", "data_type": direction, "input": group["input"],
                                 "initial": group["initial"], "goal": group["goal"],
                                 "target": c["decoded"], "generated_ids": list(c["generated_ids"]), "candidate_ids": []}
            distinct[key]["candidate_ids"].append(cid)
        if group["retained_ids"] != passed:
            raise ValueError("Recorded retained IDs disagree with re-executed successes")
        nll = group["retained_token_nll"]
        if ((not scores and nll is not None) or (scores and
                (type(nll) not in (float, int) or not math.isclose(nll, -math.fsum(scores) / len(scores), abs_tol=1e-8)))):
            raise ValueError("Retained target NLL disagrees with candidate model log probabilities")
        sampled += len(candidates)
        accepted += len(passed)
        unique = len(unique_keys)
        group_counts.append({"task_id": group["task_id"], "sampled": len(candidates), "accepted": len(passed),
                             "acceptance_rate": len(passed) / len(candidates),
                             "unique_accepted": unique, "accepted_duplicates": len(passed) - unique})

    ordered = [distinct[key] for key in sorted(distinct)]
    ready = len(ordered) >= train_examples
    rows = random.Random(seed).sample(ordered, train_examples) if ready else []
    report = {
        "ready": ready, "status": "READY" if ready else "INSUFFICIENT_ELIGIBLE", "seed": seed,
        "requested_examples": train_examples, "model_sha256": next(iter(models), None),
        "candidate_pool_sha256": digest(groups), "sampled": sampled, "accepted": accepted,
        "acceptance_rate": accepted / sampled if sampled else None, "eligible_unique": len(ordered),
        "accepted_duplicates": accepted - len(ordered), "group_counts": group_counts,
        "lineage": {row["id"]: row["candidate_ids"] for row in ordered},
        "selected_ids": [row["id"] for row in rows], "selected_sha256": digest(rows),
        "tokenizer_id": lm.CODEC, "actual_training_tokens": None,
        "by_source": {SOURCE: {"sampled": len(rows)}},
        "by_type": {d: {"sampled": sum(r["data_type"] == d for r in rows)} for d in ("up", "down")},
    }
    return {"rows": rows, "report": report}


def fit_selected(model, selection, *, training, update, run_id, directory):
    """Use the fixed row budget or skip the update. Persist the actual optimizer events."""
    rows, report = selection["rows"], selection["report"]
    if (type(update) is not bool or set(training) != {"batch_size", "epochs", "learning_rate"}
            or any(type(training[key]) is not int or training[key] < 1 for key in ("batch_size", "epochs"))
            or type(training["learning_rate"]) not in (int, float)
            or not math.isfinite(training["learning_rate"]) or training["learning_rate"] <= 0):
        raise ValueError("Invalid update switch or training configuration")
    if report["requested_examples"] % training["batch_size"]:
        raise ValueError("Fixed row budget must divide into complete batches")
    ready = report["eligible_unique"] >= report["requested_examples"]
    if (report["ready"] is not ready or len(rows) != (report["requested_examples"] if ready else 0)
            or report["selected_sha256"] != digest(rows)
            or report["selected_ids"] != [r["id"] for r in rows] or len(set(report["selected_ids"])) != len(rows)):
        raise ValueError("Selection differs from the fixed budget or its bound rows")
    for row in rows:
        direction = _task(row)
        _, _, success = _execute(CounterTools(row["initial"]), row["goal"], row["target"], True, over_budget=False)
        if (row["split"] != "TRAIN" or row["source"] != SOURCE or not row["candidate_ids"]
                or row["data_type"] != direction or not success
                or any(not cid.startswith(row["task_id"] + "/sample-") for cid in row["candidate_ids"])
                or lm.target_ids(row["target"]) != row["generated_ids"]
                or row["candidate_ids"] != report["lineage"].get(row["id"])
                or row["id"] != row["candidate_ids"][0]):
            raise ValueError("Training target is not bound to the selected sampled token IDs")
    initial = lm.weights_sha256(model)
    if report["model_sha256"] is not None and initial != report["model_sha256"]:
        raise ValueError("Student initialization differs from the candidate source model")
    save_json(directory / "selection.json", selection)
    applied = ready and update
    status = "UPDATED" if applied else ("FROZEN_CONTROL" if ready else "INSUFFICIENT_ELIGIBLE")
    events, losses = lm.fit(model, selection, training) if applied else ([], [])
    event_log = {"schema_version": "sft-consumption-v1", "completed": applied, "run_id": run_id,
                 "status": status, "selected_sha256": report["selected_sha256"], "tokenizer_id": lm.CODEC,
                 "microbatch_count": len(events), "microbatches": events}
    consumption = directory / "consumption.json"
    save_json(consumption, event_log)
    actual = {"actual_training_tokens": 0, "actual_supervised_tokens": 0}
    if applied:
        actual = with_training_consumption(selection, consumption, expected_log_sha256=sha256(consumption), run_id=run_id)
        lengths = {lm.token_counts(row) for row in rows}
        if len(lengths) != 1:
            raise ValueError("Unexpected variable length among successful counter actions")
        _check_consumption(selection, events, actual, losses, {"training": training}, lengths.pop())
    final = lm.weights_sha256(model)
    if applied != (initial != final):
        raise ValueError("Measured parameter change differs from the RSFT condition")
    metrics = {"optimizer_steps": len(events), "actual_training_tokens": actual["actual_training_tokens"],
               "actual_supervised_tokens": actual["actual_supervised_tokens"],
               "selected_examples": len(rows), "eligible_unique": report["eligible_unique"], "updates_applied": int(applied)}
    save_json(directory / "fitting.json", {"status": status, "initial_sha256": initial, "final_sha256": final,
                                          "optimizer_step_losses": losses, "metrics": metrics,
                                          "consumption_sha256": sha256(consumption)})
    return metrics
