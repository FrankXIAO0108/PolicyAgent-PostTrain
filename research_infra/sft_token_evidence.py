"""Recover causal model scores for the actual greedy completions in a bound counter SFT run."""
from pathlib import Path

from contracts.json_io import canonical_json_sha256
from contracts.provenance import digest
from . import sft_lm as lm
from .credit import Token, token_prefix_hashes
from .replay import CounterTools
from .sft_counter import _execute, make_corpus
from .tracker import read_json, read_run
from .trajectory import read_episodes


CODEC_SHA256 = canonical_json_sha256({
    "codec": lm.CODEC, "bytes": "UTF-8 byte values 0..255", "pad": lm.PAD,
    "bos": lm.BOS, "sep": lm.SEP, "eos": lm.EOS,
})
REQUIRED = {"after.json", "after.jsonl", "training.json", "checkpoint/model.safetensors",
            "checkpoint/config.json", "checkpoint/generation_config.json"}


def _score_greedy(model, prompt, generated, episode, binding, prediction_index):
    """Unconstrained argmax determines selection; log_softmax measures the underlying LM."""
    import torch

    prefix = list(prompt)
    hashes = token_prefix_hashes(prefix, generated)
    action = episode.steps[0]
    rows = []
    for pos, (selected, prefix_hash) in enumerate(zip(generated, hashes, strict=True)):
        ids = torch.tensor([prefix], dtype=torch.long, device="cpu")
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1]
        if not torch.isfinite(logits).all() or int(logits.argmax()) != selected:
            raise ValueError("Archived token disagrees with the checkpoint greedy decision")
        rows.append(Token(
            episode_id=episode.episode_id, step_id=action.step_id, action_id=action.action_id,
            token_id=selected, token_position=pos, mask=True,
            token_text=chr(selected) if selected < 128 else None,
            termination_reason=episode.termination_reason if pos == len(generated) - 1 else None,
            logprob=float(logits.log_softmax(dim=-1)[selected]),
            source=f"{binding['run_id']}/after.json#/predictions/{prediction_index}/generated_ids/{pos}",
            sources={"logprob": "frozen SFT checkpoint forward, log_softmax on the actual causal prefix"},
            score_models={"logprob": binding["model_sha256"]},
            tokenizer_sha256=binding["tokenizer_sha256"], prefix_sha256=prefix_hash,
        ))
        prefix.append(selected)
    return rows


def _bind_prediction(row, episode, task, binding, budget):
    ids = row["generated_ids"]
    if (not isinstance(ids, list) or not 0 < len(ids) <= budget
            or any(type(i) is not int or not 0 <= i < lm.VOCAB_SIZE for i in ids)
            or lm.EOS in ids[:-1] or (ids[-1] != lm.EOS and len(ids) != budget)):
        raise ValueError("Invalid greedy completion or termination boundary")
    prefix = lm.prefix_ids(task["input"])
    if (row["prompt"] != task["input"] or row["input_ids"] != prefix
            or any(type(i) is not int for i in row["input_ids"])):
        raise ValueError("Archived prompt or input IDs differ from the bound task and codec")
    text, ended = lm.decode_generated(ids)
    if row["decoded"] != text or row["ended_with_eos"] is not ended:
        raise ValueError("Decoded output differs from emitted token IDs")
    state = task["metadata"]
    env = CounterTools(state["initial"])
    step, stop, success = _execute(env, state["goal"], text, ended, over_budget=False)
    # Re-execution reproduces the action and state, not the observation time.
    if (len(episode.steps) != 1 or episode.steps[0].model_dump(exclude={"timestamp"})
            != step.model_dump(exclude={"timestamp"})):
        raise ValueError("Replayed step and source episode disagree")
    if (row["episode_id"] != "after/" + task["task_id"] or episode.episode_id != row["episode_id"]
            or episode.experiment_id != binding["run_id"] or episode.benchmark != "sft-counter-v1"
            or episode.model_name != "cpu-gpt2-" + binding["model_sha256"]
            or episode.task_category != task["data_type"] or row["direction"] != task["data_type"]
            or row["initial"] != state["initial"] or row["goal"] != state["goal"]
            or row["final_state"] != env.value
            or episode.termination_reason != stop or row["termination_reason"] != stop
            or row["task_success"] is not success or episode.task_success is not success
            or episode.reward != float(success) or episode.input_tokens != len(prefix)
            or episode.output_tokens != len(ids)):
        raise ValueError("Prediction, execution outcome and source episode disagree")
    return prefix, ids


def load_scored_run(path):
    """Return source binding and per-episode Token lists for completed counter SFT runs."""
    root = Path(path).resolve()
    run = read_run(root)
    manifest, result = run["manifest"], run["result"]
    config = manifest["config"]
    settings = config["settings"]
    if (run["status"] != "COMPLETED" or config["kind"] != "data_mixture"
            or settings["prompt"] != {"generator": "counter-sft-v1", "codec": lm.CODEC}
            or settings["evaluation"]["decoder"] != "unconstrained_greedy"):
        raise ValueError("Scoring requires a completed greedy counter SFT mixture run")
    if REQUIRED - result["artifacts"].keys():
        raise ValueError("Missing bound predictions, episodes, training metadata or checkpoint files")
    recorded = {name for name in result["artifacts"] if name.startswith("checkpoint/")}
    actual = {p.relative_to(root).as_posix() for p in (root / "checkpoint").rglob("*") if p.is_file()}
    if recorded != actual:
        raise ValueError("Checkpoint directory contains unbound files")
    after = read_json(root / "after.json")
    episodes = read_episodes(root / "after.jsonl")
    predictions = after["predictions"]
    dataset = settings["dataset"]
    _, tasks = make_corpus(dataset["train_initials"], dataset["eval_initials"])
    task_ids = settings["task_ids"]
    if (digest(tasks) != dataset["held_out_sha256"] or [task["task_id"] for task in tasks] != task_ids
            or [p["task_id"] for p in predictions] != task_ids or [ep.task_id for ep in episodes] != task_ids):
        raise ValueError("Source task identities or ordering differ from the frozen held-out set")
    model_hash = after["model_sha256"]
    if read_json(root / "training.json")["final_sha256"] != model_hash:
        raise ValueError("Evaluation model differs from the final training checkpoint")
    binding = {"run_id": manifest["run_id"], "result_sha256": result["result_sha256"],
               "manifest_sha256": result["manifest_sha256"], "model_sha256": model_hash,
               "codec": lm.CODEC, "tokenizer_sha256": CODEC_SHA256,
               "artifacts": result["artifacts"]}
    budget = settings["evaluation"]["max_new_tokens"]
    if type(budget) is not int or budget < 1:
        raise ValueError("Expected a positive greedy decode budget")
    inputs = [_bind_prediction(row, ep, task, binding, budget)
              for row, ep, task in zip(predictions, episodes, tasks, strict=True)]

    import torch

    scored = []
    with lm.cpu_session(), torch.inference_mode():
        model = lm.load_checkpoint(root / "checkpoint")
        if lm.weights_sha256(model) != model_hash:
            raise ValueError("Loaded weights differ from the evaluation model")
        for index, (ep, (prefix, emitted)) in enumerate(zip(episodes, inputs, strict=True)):
            tokens = _score_greedy(model, prefix, emitted, ep, binding, index)
            scored.append({"episode_id": ep.episode_id, "task_id": ep.task_id, "action_id": ep.steps[0].action_id,
                           "termination_reason": ep.termination_reason, "outcome_reward": ep.reward,
                           "task_success": ep.task_success, "tokens": tokens})
    return binding, scored
