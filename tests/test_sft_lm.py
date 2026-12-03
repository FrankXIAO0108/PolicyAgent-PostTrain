import math
from types import SimpleNamespace

import pytest

from research_infra import sft_lm as lm


DIMS = {"context_length": 20, "width": 8, "heads": 2, "layers": 1}


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    with lm.cpu_session():
        yield torch


def test_byte_codec_counts_and_invalid_output():
    assert lm.prefix_ids("A") == [lm.BOS, 65, lm.SEP]
    assert lm.target_ids("é") == [195, 169, lm.EOS]
    assert lm.token_counts({"input": "A", "target": "é"}) == (6, 3)
    assert lm.decode_generated([195, 169, lm.EOS]) == ("é", True)
    assert lm.decode_generated([65]) == ("A", False)
    assert lm.decode_generated([float(lm.EOS)]) == (None, False)
    for tokens in ([195], [lm.PAD], [65, lm.SEP, lm.EOS], [lm.EOS, lm.EOS]):
        assert lm.decode_generated(tokens) == (None, tokens[-1] == lm.EOS)


def test_nll_is_causal_and_masks_prompt_and_padding(torch_cpu):
    torch = torch_cpu
    rows = [{"input": "ab", "target": "é"}, {"input": "x", "target": "z"}]
    model = lm.new_model(51, DIMS)
    x, mask, labels = lm._batch(rows, DIMS["context_length"])
    assert labels.tolist() == [[-100] * 4 + [195, 169, lm.EOS], [-100] * 3 + [122, lm.EOS, -100, -100]]
    assert mask.tolist()[1] == [1, 1, 1, 1, 1, 0, 0]
    expected = []
    with torch.inference_mode():
        for row in rows:
            prefix = lm.prefix_ids(row["input"])
            terms = []
            for token in lm.target_ids(row["target"]):
                logits = model(torch.tensor([prefix])).logits[0, -1]
                terms.append(-float(logits.log_softmax(0)[token]))
                prefix.append(token)
            actual, count = lm.target_nll(model, row)
            assert count == len(terms) and actual == pytest.approx(sum(terms), abs=1e-5)
            expected.extend(terms)
        total, count = lm._nll(model, x, mask, labels)
        assert count == 5 and float(total) == pytest.approx(sum(expected), abs=1e-5)


def test_free_generation_emits_only_unmodified_model_predictions(torch_cpu):
    torch = torch_cpu

    class FixedLogits(torch.nn.Module):
        config = SimpleNamespace(n_positions=10)

        def __init__(self, seq):
            super().__init__()
            self.seq, self.inputs = seq, []

        def forward(self, input_ids, attention_mask):
            logits = torch.zeros((1, input_ids.shape[1], lm.VOCAB_SIZE))
            logits[0, -1, self.seq[len(self.inputs)]] = 5.
            self.inputs.append(input_ids.tolist()[0])
            return SimpleNamespace(logits=logits)

    model = FixedLogits([65, lm.EOS])
    assert lm.predict(model, "x", 5) == ([65, lm.EOS], "A", True)
    assert model.inputs == [lm.prefix_ids("x"), [*lm.prefix_ids("x"), 65]]
    assert lm.predict(FixedLogits([lm.PAD, 65]), "x", 2) == ([lm.PAD, 65], None, False)
    with pytest.raises(ValueError, match="context"):
        lm.predict(model, "x", 10)


def test_cpu_training_updates_parameters_and_restores_checkpoint(torch_cpu, tmp_path):
    torch = torch_cpu
    original_rng = torch.get_rng_state()
    model = lm.new_model(8, DIMS)
    before = lm.weights_sha256(model)
    assert torch.equal(original_rng, torch.get_rng_state()) and before == lm.weights_sha256(lm.new_model(8, DIMS))
    assert before != lm.weights_sha256(lm.new_model(9, DIMS))
    rows = [{"input": "x", "target": "a", "split": "TRAIN", "source": "one@v1", "id": "1"},
            {"input": "xy", "target": "b", "split": "TRAIN", "source": "two@v1", "id": "2"}]
    before_nll = sum(lm.target_nll(model, r)[0] for r in rows)
    recipe = {"batch_size": 2, "epochs": 3, "learning_rate": .02}
    events, losses = lm.fit(model, {"rows": rows}, recipe)
    assert len(losses) == len(events) == 3 and all(math.isfinite(v) for v in losses)
    assert losses[0] == pytest.approx(before_nll / 4., abs=1e-5)
    assert events[0] == {"index": 0, "rows": [
        {"source": "one@v1", "id": "1", "sequence_tokens": 5, "supervised_tokens": 2},
        {"source": "two@v1", "id": "2", "sequence_tokens": 6, "supervised_tokens": 2},
    ]}
    assert [e["index"] for e in events] == [0, 1, 2]
    after = lm.weights_sha256(model)
    assert after != before and sum(lm.target_nll(model, r)[0] for r in rows) < before_nll
    path = tmp_path / "checkpoint"
    lm.save_checkpoint(model, path)
    assert (path / "model.safetensors").is_file() and not (path / "pytorch_model.bin").exists()
    loaded = lm.load_checkpoint(path)
    assert lm.weights_sha256(loaded) == after
    assert lm.predict(loaded, "q", 3) == lm.predict(model, "q", 3)
    with pytest.raises(FileExistsError):
        lm.save_checkpoint(model, path)
    with pytest.raises(ValueError, match="local"):
        lm.load_checkpoint(tmp_path / "missing")
    with pytest.raises(ValueError, match="training split"):
        lm.fit(model, {"rows": [{**r, "split": "TEST"} for r in rows]}, recipe)


def test_cpu_session_restores_threads_on_exception(torch_cpu):
    torch = torch_cpu
    torch.set_num_threads(2)
    with pytest.raises(RuntimeError):
        with lm.cpu_session():
            assert torch.get_num_threads() == 1
            raise RuntimeError("interrupted")
    assert torch.get_num_threads() == 2
