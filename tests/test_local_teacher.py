from dataclasses import replace
from pathlib import Path

import pytest

from contracts.json_io import canonical_json_sha256
from research_infra import sft_lm as lm
from research_infra.local_teacher import LocalTeacher
from research_infra.teacher import Prediction, ScoreProvider, full_kl
from research_infra.tracker import read_json


SOURCE = (Path(__file__).resolve().parents[1] / "experiments/20261130_sft_mixture_cpu"
          / "runs/2b7c178fd89e42e48094bd95fea43e77")


@pytest.fixture(scope="module")
def teacher():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model_hash = read_json(SOURCE / "training.json")["final_sha256"]
    with lm.cpu_session():
        yield LocalTeacher(SOURCE / "checkpoint", expected_model_sha256=model_hash)


def test_once_per_completion_matches_causal_prefix_forwards(teacher):
    import torch

    prefix, emitted = lm.prefix_ids("raise counter from 31"), lm.target_ids("add +1")
    forwards = []
    handle = teacher._model.register_forward_hook(
        lambda model, args, outputs: forwards.append((outputs.logits.device.type, torch.is_grad_enabled()))
    )
    try:
        scored = teacher.score("opd/1", prefix, emitted)
        provider: ScoreProvider = scored
        assert len(scored.observations) == len(emitted)
        for i, token in enumerate(emitted):
            binding = Prediction("opd/1", i, token, lm.VOCAB_SIZE, teacher.tokenizer_sha256,
                                 canonical_json_sha256(prefix + emitted[:i]))
            row = provider.observe(binding)
            assert row is scored.observations[i]
            assert (row.backend, row.kind, row.model_version) == ("local", "full_logits", teacher.model_version)
            assert len(row.logits) == lm.VOCAB_SIZE
        assert forwards == [("cpu", False)]
    finally:
        handle.remove()

    # The teacher selects minus on this checkpoint, but its probabilities are
    # computed on the supplied student's plus action, including the suffix.
    assert lm.predict(teacher._model, "raise counter from 31", len(emitted))[0] != emitted
    with torch.inference_mode():
        for i, observed in enumerate(scored.observations):
            ids = torch.tensor([prefix + emitted[:i]], device="cpu")
            reference = teacher._model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1].double()
            torch.testing.assert_close(torch.tensor(observed.logits, dtype=torch.float64), reference,
                                       atol=2e-6, rtol=1e-5)
            assert observed.chosen() == pytest.approx(float(reference.log_softmax(-1)[emitted[i]]), abs=2e-6)
            assert full_kl(observed, observed) == pytest.approx(0, abs=1e-12)
    assert all(not p.requires_grad and p.grad is None for p in teacher._model.parameters())
    assert lm.weights_sha256(teacher._model) == teacher.model_version


def test_binding_rejects_cross_episode_prefix_token_and_codec(teacher):
    scored = teacher.score("a", lm.prefix_ids("x"), [42])
    b = scored.observations[0].binding
    for wrong in (replace(b, episode_id="b"), replace(b, prefix_sha256="a" * 64),
                  replace(b, tokenizer_sha256="f" * 64), replace(b, token_id=41),
                  replace(b, token_position=1), replace(b, vocab_size=300)):
        with pytest.raises(ValueError, match="Prediction"):
            scored.observe(wrong)


def test_teacher_input_boundaries(teacher):
    prefix = lm.prefix_ids("a")
    size = teacher._model.config.n_positions - len(prefix) + 1
    assert len(teacher.score("e", prefix, [65] * size).observations) == size
    for prompt, generated in (
        (prefix, []), (prefix, [65] * (size + 1)), ([lm.BOS, lm.PAD, lm.SEP], [11]),
        ([lm.BOS, 255, lm.SEP], [11]), ([lm.BOS, 0], [65]),
        (prefix, [lm.EOS, 13]), (prefix, [True]), (prefix, [lm.VOCAB_SIZE]),
    ):
        with pytest.raises(ValueError):
            teacher.score("e", prompt, generated)


def test_checkpoint_mismatch(teacher):
    with pytest.raises(ValueError, match="checkpoint"):
        LocalTeacher(SOURCE / "checkpoint", expected_model_sha256="0" * 64)


def test_verify_frozen_measures_weights_and_training_state(teacher):
    import torch

    local = LocalTeacher(SOURCE / "checkpoint", expected_model_sha256=teacher.model_version)
    assert local.verify_frozen() == teacher.model_version
    local._model.transformer.drop.train()
    with pytest.raises(ValueError, match="frozen evaluation"):
        local.verify_frozen()
    local._model.eval()
    parameter = next(local._model.parameters())
    parameter.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen evaluation"):
        local.verify_frozen()
    parameter.requires_grad_(False)
    with torch.no_grad():
        parameter.view(-1)[0].add_(1.)
    with pytest.raises(ValueError, match="Teacher weights"):
        local.verify_frozen()
