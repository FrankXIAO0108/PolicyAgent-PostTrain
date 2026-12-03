import math
from pathlib import Path

import pytest

from contracts.json_io import canonical_json_sha256
from research_infra import rsft_candidates as sampler
from research_infra import sft_lm as lm
from research_infra.sft_counter import make_corpus


SOURCE = (Path(__file__).resolve().parents[1] / "experiments/20261130_sft_mixture_cpu/runs"
          / "2b7c178fd89e42e48094bd95fea43e77/checkpoint")
SETTINGS = {"seed": 17, "group_size": 4, "temperature": .25, "max_new_tokens": 8}


@pytest.fixture
def policy():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    with lm.cpu_session():
        yield lm.load_checkpoint(SOURCE)


def prompts():
    data, _ = make_corpus([60], [81])
    return [{k: row[k] for k in ("input", "task_id", "metadata", "split")}
            for key in ("up@v1", "down@v1") for row in data[key]]


def test_independent_cpu_streams_match_raw_model_sampler_and_execution(policy):
    import torch

    records = []
    rng = torch.get_rng_state().clone()
    checked = sampler.sample_groups(policy, prompts(), on_group=records.append, **SETTINGS)
    assert checked == records
    assert torch.equal(torch.get_rng_state(), rng)
    assert checked[::-1] == sampler.sample_groups(policy, prompts()[::-1], **SETTINGS)
    hashes, seeds, retained_count = set(), set(), 0
    with torch.inference_mode():
        for task, group in zip(prompts(), checked, strict=True):
            accepted, accepted_nll = [], []
            for c in group["candidates"]:
                ids = [lm.BOS, *task["input"].encode("utf-8"), lm.SEP]
                assert c["input_ids"] == ids
                index = c["member"]
                seed = int(canonical_json_sha256([17, task["task_id"], index])[:16], 16) % (2 ** 63)
                assert c["sampling_seed"] == seed and c["model_sha256"] == lm.weights_sha256(policy)
                assert c["candidate_id"] == f"{task['task_id']}/sample-{index}"
                assert c["episode_id"] == c["candidate_id"] and c["action_id"] == c["step"]["action_id"]
                seeds.add(seed)
                hashes.add(c["model_sha256"])
                generator = torch.Generator().manual_seed(seed)
                emitted = []
                for token, mlog, slog in zip(c["generated_ids"], c["model_logprobs"], c["sampling_logprobs"], strict=True):
                    inp = torch.tensor([ids + emitted])
                    logits = policy(inp).logits[0, -1].double()
                    log_sampler = (logits / SETTINGS["temperature"]).log_softmax(-1)
                    assert int(torch.multinomial(log_sampler.exp(), 1, generator=generator)) == token
                    assert float(log_sampler[token]) == pytest.approx(slog, abs=1e-10)
                    assert float(logits.log_softmax(-1)[token]) == pytest.approx(mlog, abs=1e-10)
                    emitted.append(token)
                assert emitted[-1] == lm.EOS or len(emitted) == SETTINGS["max_new_tokens"]
                text, ended = lm.decode_generated(emitted)
                delta = {"add +1": 1, "add -1": -1}.get(text, 0) if ended else 0
                assert c["final_state"] == c["initial"] + delta
                success = c["final_state"] == task["metadata"]["goal"]
                assert c["task_success"] is success and c["reward"] == float(success)
                if success:
                    accepted.append(c["candidate_id"])
                    accepted_nll.extend(-v for v in c["model_logprobs"])
            assert accepted == group["retained_ids"]
            if accepted:
                assert group["retained_token_nll"] == pytest.approx(math.fsum(accepted_nll) / len(accepted_nll))
            else:
                assert group["retained_token_nll"] is None
            retained_count += len(accepted)
    assert len(seeds) == 8 and len(hashes) == 1 and 0 < retained_count < 8


def test_execution_gate_keeps_identical_independent_draws_and_rejects_truncation(policy, monkeypatch):
    task = prompts()[0]
    task["target"] = "deliberately incorrect hidden reference"
    repeated = lm.target_ids("add +1")
    outputs = iter([repeated, repeated, list(b"add +1"), lm.target_ids("add -1")])
    streams = []

    def fixed_draw(model, prefix, generator, temperature, budget):
        assert prefix == lm.prefix_ids(task["input"])
        streams.append(generator.initial_seed())
        emitted = next(outputs)
        return emitted, [-1.5] * len(emitted), [-.3] * len(emitted)

    monkeypatch.setattr(sampler, "_draw", fixed_draw)
    group, = sampler.sample_groups(policy, [task], **SETTINGS)
    assert len(set(streams)) == 4
    assert [c["termination_reason"] for c in group["candidates"]] == [
        "GOAL_REACHED", "GOAL_REACHED", "MISSING_EOS", "GOAL_MISSED"]
    assert [c["final_state"] for c in group["candidates"]] == [61, 61, 60, 59]
    assert group["retained_ids"] == ["up-60/sample-0", "up-60/sample-1"]
    assert group["retained_token_nll"] == pytest.approx(1.5)


def test_sampling_refuses_bad_budget_groups_and_nontrain_tasks(policy):
    task = prompts()[0]
    for change in ({"temperature": 0}, {"temperature": float("nan")}, {"group_size": 1}, {"max_new_tokens": 80}):
        with pytest.raises(ValueError):
            sampler.sample_groups(policy, [task], **{**SETTINGS, **change})
    for tasks in ([task, task], [{**task, "split": "VALIDATION"}], [{**task, "metadata": {"initial": 60, "goal": 61.5}}]):
        with pytest.raises(ValueError):
            sampler.sample_groups(policy, tasks, **SETTINGS)
