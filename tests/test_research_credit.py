import math
from dataclasses import replace
from pathlib import Path

import pytest

from research_infra.credit import Token, assign_advantage, assign_credit, from_mini_trajectory
from research_infra.teacher import Observation, Prediction, attach, full_kl


def tokens():
    return [Token("e", 0, "read", 0, 1, True, "fixture"),
            Token("e", 0, None, 1, 2, False, "fixture"),
            Token("e", 1, "add", 2, 1, True, "fixture"),
            Token("e", 1, "add", 3, 0, True, "fixture")]


@pytest.mark.parametrize(("mode", "evidence", "rewards"), [
    ("step", {1: .6}, [None, None, .3, .3]),
    ("action", {"read": .7}, [.7, None, None, None]),
    ("episode", {"e": 1}, [None, None, None, 1]),
    ("token", {3: -.4}, [None, None, None, -.4])])
def test_credit_assigns_only_bound_action_tokens(mode, evidence, rewards):
    actual = assign_credit(tokens(), mode=mode, values=evidence, origin="fixture reward")
    assert [r.reward for r in actual] == rewards
    assert not any(r.loss is not None for r in actual)


def test_mask_and_advantage():
    with pytest.raises(ValueError):
        assign_credit(tokens(), mode="token", values={1: 1})
    with pytest.raises(ValueError):
        assign_credit(tokens()[1:], mode="episode", values={"e": 1})
    out = assign_credit(tokens(), mode="step", values={0: 1})
    out = assign_advantage(out, mode="process", baseline={0: .75}, origin="critic-1")
    assert [r.advantage for r in out] == [.25, None, None, None]
    out = assign_advantage(out, mode="outcome", group_advantage=0, origin="group-1")
    assert [r.advantage for r in out] == [0, None, 0, 0]
    assert [r.reward for r in out] == [1, None, None, None]


def test_mini_model_mask_placeholder_removed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "mini-agent-rl"))
    from mini_agent_rl.contracts import Decision, StepResult, Trajectory, Transition
    action = Decision("read", "{}", (1,), (-.2,))
    result = StepResult("{}", (5,), True, 1.)
    traj = Trajectory("e", "g", "task", 0, 1, "hash", "toy_scalar", 3, (1, 5), (1, 0),
                      (-.2, 0.), (Transition(action, result),), 1., "ENV_TERMINAL")
    a, b = from_mini_trajectory(traj)
    assert a.old_logprob == -.2 and a.logprob is None
    assert b.old_logprob is None and b.termination_reason == "ENV_TERMINAL"


def test_teacher_support_and_full_kl():
    token = tokens()[0]
    b = Prediction.at(token, [0, 1], vocab_size=2, tokenizer_sha256="f" * 64)
    blackbox = Observation(b, "api", "v1", "text", text="read")
    partial = Observation(b, "api", "v1", "top_k", top_k={0: -.2})
    full = Observation(b, "local", "v2", "full_logits", logits=(0, math.log(3)))
    other = Observation(b, "local", "v3", "full_logits", logits=(0, 0))
    assert attach(token, b, full, role="student").logprob == pytest.approx(math.log(.75))
    assert attach(token, b, blackbox, role="teacher").teacher_logprob is None
    assert attach(token, b, partial, role="reference").reference_logprob is None
    assert full_kl(full, other) == pytest.approx(.25 * math.log(.5) + .75 * math.log(1.5))
    with pytest.raises(ValueError):
        full_kl(partial, full)
    with pytest.raises(ValueError):
        attach(token, replace(b, prefix_sha256="a" * 64), full, role="teacher")
    with pytest.raises(ValueError):
        Observation(b, "api", "v1", "full_logits", logits=(0,))


def test_token_rejects_forged_fields():
    with pytest.raises(ValueError):
        replace(tokens()[1], old_logprob=0., sources={"old_logprob": "invented"})
    with pytest.raises(ValueError):
        replace(tokens()[0], logprob=-1.)


def test_observations_reject_cross_role_and_alias_mutation():
    token = tokens()[0]
    a = Prediction.at(token, [0, 1], vocab_size=3, tokenizer_sha256="d" * 64)
    top = Observation(a, "api", "teacher-2", "top_k", top_k={1: -.3})
    scored = attach(token, a, top, role="teacher", expected_model="teacher-2")
    assert scored.teacher_logprob == -.3 and scored.score_models == {"teacher_logprob": "teacher-2"}
    wrong = replace(a, prefix_sha256="f" * 64)
    other = Observation(wrong, "local", "student", "selected_logprob", selected_logprob=-.4)
    with pytest.raises(ValueError, match="prefix"):
        attach(scored, wrong, other, role="student")
    with pytest.raises(ValueError, match="version"):
        attach(token, a, top, role="old", expected_model="student")
    top.top_k[0] = 0.
    with pytest.raises(ValueError, match="mass"):
        top.chosen()
    outlier = Observation(a, "local", "v2", "full_logits", logits=(1e308, -1e308, 0))
    with pytest.raises(ValueError, match="numeric"):
        full_kl(outlier, outlier)
