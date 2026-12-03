from copy import deepcopy
import json
import math

import pytest

from contracts.provenance import ROOT, digest
from research_infra import sft_lm as lm
from research_infra.dpo_cpu import prepare_pairs, run_dpo
from research_infra.replay import CounterTools
from research_infra.sft_counter import _execute
from research_infra.tracker import read_json


ARCHIVE = ROOT / "experiments/20261130_rsft_cpu_v1"


@pytest.fixture
def pool():
    return [json.loads(line) for line in (ARCHIVE / "pools/seed-7.jsonl").read_bytes().splitlines()]


def test_pairs_use_only_opposite_executed_actions_and_keep_original_ids(pool):
    selection = prepare_pairs(pool, seed=7, pair_budget=12)
    report = selection["report"]
    assert report["eligible_unique_pairs"] == 12 and report["sampled_candidates"] == 192
    assert report["ready"] and not report["unpaired_task_ids"] and report["selected_sha256"] == digest(selection["pairs"])
    assert selection == prepare_pairs(pool, seed=7, pair_budget=12)
    by_id = {c["candidate_id"]: c for g in pool for c in g["candidates"]}
    accounted = []
    for group in report["group_counts"]:
        accounted.extend(group["chosen_ids"] + group["rejected_ids"] + [c["candidate_id"] for c in group["excluded"]])
    assert set(accounted) == set(by_id) and len(accounted) == len(by_id) == 192
    for pair in selection["pairs"]:
        for side, stop in (("chosen", "GOAL_REACHED"), ("rejected", "GOAL_MISSED")):
            c = pair[side]
            for candidate_id in c["candidate_ids"]:
                original = by_id[candidate_id]
                assert original["task_id"] == pair["task_id"]
                assert original["termination_reason"] == stop and original["step"]["arguments_valid"]
                assert original["generated_ids"] == c["generated_ids"] and c["generated_ids"][-1] == lm.EOS
        assert pair["chosen"]["generated_ids"] != pair["rejected"]["generated_ids"]
    assert not prepare_pairs(pool, seed=7, pair_budget=13)["pairs"]


def test_missing_clean_negative_or_modified_execution(pool):
    group = pool[0]
    for c in group["candidates"]:
        if c["termination_reason"] != "GOAL_MISSED":
            continue
        c["generated_ids"].pop()
        c["model_logprobs"].pop()
        c["sampling_logprobs"].pop()
        c["ended_with_eos"] = False
        env = CounterTools(group["initial"])
        step, stop, _ = _execute(env, group["goal"], c["decoded"], False, over_budget=False)
        c.update(termination_reason=stop, final_state=env.value, step=step.model_dump())
    out = prepare_pairs([group], seed=7, pair_budget=1)
    assert out["pairs"] == [] and out["report"]["status"] == "INSUFFICIENT_ELIGIBLE"
    assert out["report"]["unpaired_task_ids"] == [group["task_id"]]
    group["candidates"][0]["final_state"] += 1
    with pytest.raises(ValueError, match="execution evidence"):
        prepare_pairs([group], seed=7, pair_budget=1)


def test_real_dpo_matches_independent_ce_logratio_optimizer(pool):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    source = read_json(ARCHIVE / "preparation.json")["bindings"]["7"]["source_run_id"]
    path = ROOT / "experiments/20261130_sft_mixture_cpu/runs" / source / "checkpoint"
    selection = prepare_pairs(pool, seed=7, pair_budget=1)
    pair, = selection["pairs"]
    config = dict(beta=.1, learning_rate=.0005, batch_size=1, epochs=2)
    with lm.cpu_session():
        reference, student, independent = (lm.load_checkpoint(path) for _ in range(3))
        before = lm.weights_sha256(reference)
        with pytest.raises(ValueError, match="separate weights"):
            run_dpo(student, student, selection, update_student=True, **config)
        assert run_dpo(student, reference, prepare_pairs(pool, seed=7, pair_budget=13),
                       update_student=True, **config) == []
        baseline = run_dpo(student, reference, selection, update_student=False, **config)
        assert all(r["loss"] == pytest.approx(math.log(2.)) and r["gradient_l2_norm"] is None for r in baseline)
        assert lm.weights_sha256(student) == before
        captured = []
        records = run_dpo(student, reference, selection, update_student=True, on_step=captured.append, **config)
        assert records == captured and len(records) == 2
        assert before == records[0]["student_before_sha256"] != records[0]["student_after_sha256"]
        assert records[0]["student_after_sha256"] == records[1]["student_before_sha256"]
        assert lm.weights_sha256(student) == records[-1]["student_after_sha256"] != before
        assert lm.weights_sha256(reference) == before and all(not p.requires_grad and p.grad is None for p in reference.parameters())

        # Independent tokenwise cross entropy is summed over original targets,
        # never over the conditioning prompt. Gradients flow only to the policy.
        def sequence_sum(model, target):
            prefix = pair["input_ids"]
            ids = torch.tensor([prefix + target[:-1]], device="cpu")
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, len(prefix)-1:].double()
            return -torch.nn.functional.cross_entropy(logits, torch.tensor(target), reduction="sum")

        ch, rej = pair["chosen"]["generated_ids"], pair["rejected"]["generated_ids"]
        ref_margin = sequence_sum(reference, ch) - sequence_sum(reference, rej)
        optimizer = torch.optim.AdamW(independent.parameters(), lr=config["learning_rate"], weight_decay=0.)
        for step in records:
            win, lose = sequence_sum(independent, ch), sequence_sum(independent, rej)
            loss = torch.nn.functional.softplus(-config["beta"] * (win - lose - ref_margin))
            assert loss.item() == pytest.approx(step["loss"], abs=1e-6)
            assert step["token_count"] == len(ch) + len(rej) and step["pair_count"] == 1
            assert step["pairs"][0]["policy_margin"] == pytest.approx((win - lose).item(), abs=1e-5)
            assert step["updated"] and step["gradient_l2_norm"] > 0
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        for actual, expected in zip(student.parameters(), independent.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

        altered = deepcopy(selection)
        altered["pairs"][0]["chosen"]["source_model_logprobs"][0] -= .02
        altered["report"]["selected_sha256"] = digest(altered["pairs"])
        with pytest.raises(ValueError, match="source|Original selected"):
            run_dpo(lm.load_checkpoint(path), reference, altered, update_student=True, **config)
        swapped = deepcopy(selection)
        p = swapped["pairs"][0]
        p["chosen"], p["rejected"] = p["rejected"], p["chosen"]
        swapped["report"]["selected_sha256"] = digest(swapped["pairs"])
        with pytest.raises(ValueError, match="preference side"):
            run_dpo(lm.load_checkpoint(path), reference, swapped, update_student=True, **config)
