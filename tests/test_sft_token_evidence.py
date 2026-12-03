import json
from pathlib import Path
import shutil

import pytest

from contracts.provenance import digest
from research_infra import sft_lm as lm
from research_infra.credit import token_prefix_hashes
from research_infra.sft_token_evidence import CODEC_SHA256, load_scored_run
from research_infra.tracker import read_json, sha256


SOURCE = (Path(__file__).resolve().parents[1] / "experiments" / "20261130_sft_mixture_cpu"
          / "runs" / "10138c0118b1475d8d4ba88b37dd5b31")


def test_scores_actual_frozen_greedy_tokens():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    binding, scored = load_scored_run(SOURCE)
    after = read_json(SOURCE / "after.json")
    assert binding["run_id"] == SOURCE.name and binding["model_sha256"] == after["model_sha256"]
    assert binding["artifacts"]["after.jsonl"] == sha256(SOURCE / "after.jsonl")
    assert len(scored) == 12 and sum(e["task_success"] for e in scored) == 6
    assert sum(len(e["tokens"]) for e in scored) == 84
    first = after["predictions"][0]
    tokens = scored[0]["tokens"]
    assert [t.token_id for t in tokens] == first["generated_ids"]
    assert [t.token_position for t in tokens] == list(range(7))
    assert tokens[3].source == f"{SOURCE.name}/after.json#/predictions/0/generated_ids/3"
    assert [t.prefix_sha256 for t in tokens] == list(token_prefix_hashes(first["input_ids"], first["generated_ids"]))
    assert all(t.mask and t.action_id == scored[0]["action_id"] and t.step_id == 0
               and t.tokenizer_sha256 == CODEC_SHA256 for t in tokens)
    assert all(t.old_logprob is t.reference_logprob is t.teacher_logprob is t.reward is t.advantage is t.loss is None
               for e in scored for t in e["tokens"])
    assert tokens[-1].termination_reason == first["termination_reason"]
    assert all(t.termination_reason is None for t in tokens[:-1])
    # Independently calculate all token probabilities in a single causal pass.
    prefix = first["input_ids"]
    emitted = first["generated_ids"]
    with lm.cpu_session(), torch.inference_mode():
        model = lm.load_checkpoint(SOURCE / "checkpoint")
        seq = torch.tensor([prefix + emitted[:-1]])
        logits = model(seq).logits[0, len(prefix) - 1:]
        expected = logits.log_softmax(-1).gather(1, torch.tensor(emitted)[:, None]).flatten().tolist()
    assert [t.logprob for t in tokens] == pytest.approx(expected, abs=1e-5)
    assert all(t.logprob < 0 and t.score_models["logprob"] == after["model_sha256"] for t in tokens)


def _reseal(root, name, payload):
    """Isolate semantic checks from the separate byte-integrity check."""
    path = root / name
    if name.endswith(".jsonl"):
        path.write_text("".join(json.dumps(row) + "\n" for row in payload), encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    result = read_json(root / "result.json")
    result["artifacts"][name] = sha256(path)
    del result["result_sha256"]
    result["result_sha256"] = digest(result)
    (root / "result.json").write_text(json.dumps(result), encoding="utf-8")


def test_refuses_corrupted_archive_before_loading_model(tmp_path):
    root = shutil.copytree(SOURCE, tmp_path / SOURCE.name)
    with (root / "after.json").open("ab") as fp:
        fp.write(b" ")
    with pytest.raises(ValueError, match="Artifact hash"):
        load_scored_run(root)


def test_refuses_unrecorded_checkpoint_files(tmp_path):
    root = shutil.copytree(SOURCE, tmp_path / SOURCE.name)
    (root / "checkpoint" / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unbound files"):
        load_scored_run(root)


def test_source_may_record_actual_execution_timestamps(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    root = shutil.copytree(SOURCE, tmp_path / SOURCE.name)
    episodes = [json.loads(line) for line in (root / "after.jsonl").read_bytes().splitlines()]
    for ep in episodes:
        ep["timestamp"] = ep["steps"][0]["timestamp"] = "2026-11-30T01:02:03+00:00"
    _reseal(root, "after.jsonl", episodes)
    _, rescored = load_scored_run(root)
    assert [entry["episode_id"] for entry in rescored] == [ep["episode_id"] for ep in episodes]


@pytest.mark.parametrize(("mutation", "err"), [
    ("order", "ordering"), ("input", "input IDs"), ("state", "source episode"),
    ("reward", "source episode"), ("eos", "termination boundary"),
])
def test_rejects_inconsistent_frozen_sources(tmp_path, mutation, err):
    root = shutil.copytree(SOURCE, tmp_path / SOURCE.name)
    after = read_json(root / "after.json")
    row = after["predictions"][0]
    if mutation == "order":
        after["predictions"].reverse()
    elif mutation == "input":
        row["input_ids"][-1] = lm.BOS
    elif mutation == "state":
        row["final_state"] += 1
    elif mutation == "reward":
        row["task_success"] = not row["task_success"]
    else:
        row["generated_ids"][0] = lm.EOS
    _reseal(root, "after.json", after)
    with pytest.raises(ValueError, match=err):
        load_scored_run(root)


def test_greedy_argmax_checked_against_checkpoint(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    root = shutil.copytree(SOURCE, tmp_path / SOURCE.name)
    # Two mutually consistent files describe a plausible action which this
    # checkpoint did not emit. Their hashes alone cannot detect the substitution.
    after = read_json(root / "after.json")
    pred = after["predictions"][0]
    pred.update(decoded="add -1", generated_ids=lm.target_ids("add -1"), task_success=False,
                final_state=19, termination_reason="GOAL_MISSED")
    _reseal(root, "after.json", after)
    episodes = [json.loads(line) for line in (root / "after.jsonl").read_bytes().splitlines()]
    ep = episodes[0]
    ep.update(termination_reason="GOAL_MISSED", task_success=False, reward=0.)
    ep["steps"][0].update(tool_arguments={"delta": -1}, tool_result={"value": 19},
                          environment_state={"value": 19}, step_success=False, state_consistent=False)
    _reseal(root, "after.jsonl", episodes)
    with pytest.raises(ValueError, match="greedy decision"):
        load_scored_run(root)
