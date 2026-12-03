import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from research_infra import opd_cpu
from research_infra import sft_lm as lm
from research_infra.credit import token_prefix_hashes
from research_infra.local_teacher import LocalTeacher
from research_infra.opd_cpu import run_opd, score_fixed
from research_infra.teacher import Observation


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/20261130_sft_mixture_cpu/runs"
DIMS = {"context_length": 32, "width": 12, "heads": 2, "layers": 1}
PROMPTS = [{"task_id": "a", "input": "counter A"}, {"task_id": "b", "input": "counter B"}]


@pytest.fixture
def runtime(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    with lm.cpu_session():
        teacher_model, student = lm.new_model(42, DIMS), lm.new_model(3, DIMS)
        path = tmp_path / "teacher"
        lm.save_checkpoint(teacher_model, path)
        teacher = LocalTeacher(path, expected_model_sha256=lm.weights_sha256(teacher_model))
        yield torch, teacher_model, teacher, student


def test_student_updates_are_full_kl_on_its_own_tokens(runtime, monkeypatch):
    torch, teacher_model, teacher, student = runtime
    forward = lm.predict
    calls = []

    def observe_generation(model, prompt, budget):
        produced = forward(model, prompt, budget)
        calls.append((lm.weights_sha256(model), prompt, produced[0]))
        return produced

    objective_adapter = opd_cpu.evaluate_objective

    def check_rollout_scores(adapter):
        for token, (_, scored) in zip(adapter.student_rollout.tokens, adapter.predictions, strict=True):
            assert token.old_logprob == pytest.approx(scored.chosen(), abs=1e-10)
            assert token.score_models["old_logprob"] == adapter.current_student_version
        return objective_adapter(adapter)

    monkeypatch.setattr(opd_cpu, "evaluate_objective", check_rollout_scores)
    monkeypatch.setattr(lm, "predict", observe_generation)
    flushed = []
    rounds = run_opd(student, teacher, PROMPTS, steps=2, batch_size=2, learning_rate=.0005,
                     max_new_tokens=3, update_student=True, on_step=flushed.append)
    assert flushed == rounds and len(calls) == 4
    assert rounds[0]["student_after_sha256"] == rounds[1]["student_before_sha256"]
    assert all(r["student_after_sha256"] != r["student_before_sha256"] and r["gradient_l2_norm"] > 0 for r in rounds)
    assert [c[0] for c in calls] == [r["student_before_sha256"] for r in rounds for _ in PROMPTS]
    assert [c[2] for c in calls] == [s["generated_ids"] for r in rounds for s in r["rollouts"]]

    # Independently rebuild each optimizer update, scoring one exact prefix at a
    # time. This catches causal shifts, prompt supervision and the KL direction.
    replica = lm.new_model(3, DIMS)
    optimizer = torch.optim.AdamW(replica.parameters(), lr=.0005, weight_decay=0.)
    for r in rounds:
        terms = []
        for s in r["rollouts"]:
            ids = list(s["prompt_ids"])
            seen = []
            assert s["mask"] == [False] * len(ids) + [True] * len(s["generated_ids"])
            assert s["causal_prefix_sha256"] == list(token_prefix_hashes(ids, s["generated_ids"]))
            for pos, chosen in enumerate(s["generated_ids"]):
                x = torch.tensor([ids])
                with torch.no_grad():
                    t = teacher_model(x).logits[0, -1].double().softmax(-1)
                logits = replica(x).logits[0, -1].double()
                assert int(logits.argmax()) == chosen
                log_s = logits.log_softmax(-1)
                term = torch.nn.functional.kl_div(log_s, t, reduction="sum")
                seen.append(term)
                terms.append(term)
                assert math.log(float(t[chosen])) == pytest.approx(s["teacher_model_logprobs"][pos], abs=1e-6)
                assert float(log_s[chosen].detach()) == pytest.approx(s["student_model_logprobs"][pos], abs=1e-6)
                ids.append(chosen)
            assert [v.detach().item() for v in seen] == pytest.approx(s["token_kl"], abs=1e-7)
        assert len(terms) == r["token_count"]
        objective = torch.stack(terms).mean()
        assert float(objective.detach()) == pytest.approx(r["loss"], abs=1e-7)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    for rebuilt, actual in zip(replica.parameters(), student.parameters(), strict=True):
        torch.testing.assert_close(rebuilt, actual, rtol=1e-4, atol=3e-6)


def test_no_update_and_fixed_states(runtime):
    _, _, teacher, student = runtime
    start = lm.weights_sha256(student)
    rounds = run_opd(student, teacher, PROMPTS, steps=2, batch_size=2, learning_rate=.001,
                     max_new_tokens=3, update_student=False)
    assert rounds[0]["loss"] == rounds[1]["loss"] > 0
    for r in rounds:
        assert r["student_before_sha256"] == r["student_after_sha256"] == start
        assert r["updated"] is False and r["gradient_l2_norm"] is None
        assert r["teacher_sha256"] == teacher.model_version
        for s in r["rollouts"]:
            assert s["token_kl"] == list(score_fixed(student, teacher, episode_id=s["episode_id"],
                                                     prompt_ids=s["prompt_ids"], generated_ids=s["generated_ids"]))
    # A fixed state also permits a non-argmax historical token.
    chosen = rounds[0]["rollouts"][0]["generated_ids"][0]
    assert len(score_fixed(student, teacher, episode_id="alternate", prompt_ids=lm.prefix_ids("q"),
                           generated_ids=[(chosen + 1) % 256])) == 1
    assert all(p.grad is None for p in student.parameters())


def test_eos_is_a_supervised_student_action():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    with lm.cpu_session():
        student = lm.load_checkpoint(RUNS / "e531a17b6d85478796a90b5b0e8a7ff6/checkpoint")
        path = RUNS / "2b7c178fd89e42e48094bd95fea43e77/checkpoint"
        teacher = LocalTeacher(path, expected_model_sha256=lm.weights_sha256(lm.load_checkpoint(path)))
        r, = run_opd(student, teacher, [{"task_id": "up", "input": "raise counter from 30"}],
                     steps=1, batch_size=1, learning_rate=.0005, max_new_tokens=8, update_student=False)
    gen, = r["rollouts"]
    assert gen["generated_ids"] == lm.target_ids("add +1")
    assert gen["termination_reason"] == "EOS" and gen["mask"][-1] is True
    assert r["token_count"] == len(gen["token_kl"]) == 7


def test_reject_supervised_input_and_partial_teacher(runtime):
    _, _, teacher, student = runtime
    kwargs = dict(steps=1, batch_size=1, learning_rate=.001, max_new_tokens=2, update_student=True)
    before = lm.weights_sha256(student)
    with pytest.raises(ValueError, match="input only"):
        run_opd(student, teacher, [{**PROMPTS[0], "target": "add +1"}], **kwargs)

    class Partial:
        tokenizer_sha256 = teacher.tokenizer_sha256
        model_version = teacher.model_version

        def score(self, episode_id, prompt_ids, completion_ids):
            return SimpleNamespace(observe=lambda b: Observation(b, "local", self.model_version, "text", text="x"))

    with pytest.raises(ValueError, match="incomplete vocabulary"):
        run_opd(student, Partial(), PROMPTS, **kwargs)
    assert lm.weights_sha256(student) == before
