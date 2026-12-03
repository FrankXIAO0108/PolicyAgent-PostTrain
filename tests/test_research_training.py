import math
from dataclasses import replace

import pytest

from research_infra.credit import Token
from contracts.json_io import canonical_json_sha256
from research_infra.teacher import Observation, Prediction
from research_infra.training import DPO, GRPO, OPD, PPO, RSFT, SFT, Rollout, evaluate_objective


def rollout(episode, token_id, p, reward):
    t = Token(episode, 0, "a", 0, token_id, True, "mock/v1", logprob=math.log(p),
              old_logprob=math.log(.5), reference_logprob=math.log(.5), advantage=.5,
              sources={k: "mock/prefix-1" for k in ("logprob", "old_logprob", "reference_logprob", "advantage")},
              score_models={"logprob": "student/v1", "old_logprob": "student/v1", "reference_logprob": "ref/v1"},
              tokenizer_sha256="a" * 64, prefix_sha256=canonical_json_sha256([1]))
    observation = Token(episode, 0, None, 1, 1, False, "tool result", termination_reason="ENV_TERMINAL")
    return Rollout("task", "f" * 64, "student/v1", (t, observation), reward, 12, (1,), "a" * 64, "g1")


@pytest.fixture
def rows():
    return rollout("a", 0, .75, 1.), rollout("b", 1, .25, 0.)


def test_sft_rsft_dpo(rows):
    a, b = rows
    sft = evaluate_objective(SFT(rows))
    assert sft["loss"] == pytest.approx(-(math.log(.75) + math.log(.25)) / 2)
    assert sft["target_tokens"] == 2 and not sft["parameters_updated"]
    filtered = evaluate_objective(RSFT(rows, .5))
    assert filtered["retained"] == ["a"] and filtered["loss"] == pytest.approx(-math.log(.75))
    assert evaluate_objective(RSFT(rows, 2))["loss"] is None
    assert evaluate_objective(DPO(a, b, 1))["loss"] == pytest.approx(-math.log(.75))


def test_grpo_ppo_objectives_and_group_identity(rows):
    result = evaluate_objective(GRPO(rows, 2, 12))
    normalized = .5 / (math.sqrt(.5) + 1e-4)
    assert result["advantages"] == pytest.approx({"a": normalized, "b": -normalized})
    assert result["loss"] == pytest.approx(-(.2 * normalized))
    ppo = evaluate_objective(PPO(rows[0], values={0: .5}, returns={0: 1}))
    assert ppo["loss"] == pytest.approx(-.6 + .125)
    with pytest.raises(ValueError):
        evaluate_objective(GRPO((rows[0], replace(rows[1], policy_version="stale")), 2, 12))
    with pytest.raises(ValueError):
        evaluate_objective(GRPO(rows, 2, 9))
    with pytest.raises(ValueError):
        evaluate_objective(PPO(rows[0], values={1: 1}, returns={0: 1}))


def test_opd_requires_on_policy_context_and_full_teacher(rows):
    a = rows[0]
    b = Prediction.at(a.tokens[0], [1], vocab_size=2, tokenizer_sha256="a" * 64)
    target = Observation(b, "api", "teacher/v1", "full_logits", logits=(0., 0.))
    student = Observation(b, "local", "student/v1", "full_logits", logits=(math.log(3.), 0.))
    loss = evaluate_objective(OPD(a, ((target, student),), "student/v1"))
    assert loss["loss"] == pytest.approx(.5 * math.log(4/3))
    for bad in (OPD(a, ((target, student),), "stale"), OPD(replace(a, prompt_token_ids=(0,)),
                ((target, student),), "student/v1"), OPD(a, ((Observation(b, "api", "txt", "text",
                text="Answer"), student),), "student/v1")):
        with pytest.raises(ValueError):
            evaluate_objective(bad)


def test_missing_logprob_and_data_leakage(rows):
    a, b = rows
    with pytest.raises(ValueError):
        evaluate_objective(RSFT((a, replace(b, prompt_sha256="0" * 64)), 0))
    with pytest.raises(ValueError):
        evaluate_objective(DPO(a, a))
    with pytest.raises(ValueError):
        evaluate_objective(SFT((replace(a, tokens=(replace(a.tokens[0], logprob=None),)),)))


def test_cross_model_group_and_symbolic_prefix_bindings(rows):
    a, b = rows
    with pytest.raises(ValueError, match="sampling group"):
        evaluate_objective(GRPO((a, replace(b, group_id="other")), 2, 12))
    for altered in (replace(b.tokens[0], score_models={**b.tokens[0].score_models, "reference_logprob": "other"}),
                    replace(b.tokens[0], prefix_sha256="c" * 64),
                    replace(b.tokens[0], tokenizer_sha256="c" * 64)):
        with pytest.raises(ValueError):
            evaluate_objective(DPO(a, replace(b, tokens=(altered, *b.tokens[1:]))))
    bad = replace(a.tokens[0], score_models={**a.tokens[0].score_models, "old_logprob": "stale"})
    with pytest.raises(ValueError, match="rollout policy"):
        evaluate_objective(GRPO((replace(a, tokens=(bad, *a.tokens[1:])), b), 2, 12))
    rare = replace(a.tokens[0], old_logprob=-1000.)
    result = evaluate_objective(PPO(replace(a, tokens=(rare, *a.tokens[1:])), {0: 0.}, {0: 0.}))
    assert result["loss"] == pytest.approx(-.6)


def test_real_cpu_bridge_artifacts(tmp_path):
    import json
    from research_infra.training_demo import run_training_demo
    from research_infra.tracker import sha256

    path = tmp_path / "bridge"
    report = run_training_demo(path)
    assert report["rewards"] == [1., 0., 1., 1.]
    assert report["action_tokens"] == 12 and report["observation_tokens"] == 24
    assert report["mini_scalar_sgd_update"]["logit_after"] > report["mini_scalar_sgd_update"]["logit_before"]
    assert report["research_objective"]["parameters_updated"] is False
    assert all(sha256(path / name) == h for name, h in report["artifacts"].items())
    rows = json.loads((path / "tokens.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == "research-scalar-bridge-v2"
    assert all(r["loss"] is None and "loss" not in r["sources"] for r in rows)
    assert all(r["old_logprob"] is None for r in rows if not r["mask"])
    diagnostics = json.loads((path / "token_diagnostics.json").read_text(encoding="utf-8"))
    assert diagnostics["source_sha256"] == sha256(path / "tokens.json") and not diagnostics["used_for_update"]
    assert diagnostics["measurements"] == [
        {"episode_id": r["episode_id"], "token_position": r["token_position"],
         "token_id": r["token_id"], "diagnostic_sft_nll": -r["logprob"]} for r in rows if r["mask"]]
    assert all(r["old_logprob"] == r["logprob"] == r["reference_logprob"] for r in rows if r["mask"])
