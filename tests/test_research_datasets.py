import hashlib
import json
from collections import Counter

import pytest

from research_infra.datasets import (
    DatasetRegistry,
    consumed_batch,
    sample_mixture,
    with_training_consumption,
)


def example(n, **changes):
    return dict(
        {
            "id": str(n),
            "task_id": f"task{n}",
            "input": f"Question {n}",
            "target": "answer",
            "quality": 0.9,
            "difficulty": "easy",
            "data_type": "qa",
        },
        **changes,
    )


def test_register_deduplicate_filter_sample_budget_and_restore(tmp_path):
    reg = DatasetRegistry(tmp_path)
    a = reg.register_synthetic(
        "qa",
        "v1",
        [
            example(1),
            example(2),
            example(3, quality=0.1),
            example(4, split="VALIDATION"),
            example(5, input="Question 1"),
        ],
    )
    b = reg.register_synthetic(
        "tools", "v2", [example(i, data_type="tool") for i in range(6, 10)]
    )
    with pytest.raises(FileExistsError):
        reg.register_synthetic("qa", "v1", [example(2)])
    reg = DatasetRegistry(tmp_path)
    params = dict(
        size=4,
        seed=4,
        min_quality=0.5,
        token_counter=lambda row: (
            len(row["input"].encode()) + len(row["target"].encode()),
            len(row["target"].encode()),
        ),
        tokenizer_id="fixture-utf8-bytes",
    )
    result = sample_mixture(reg, {a: 1, b: 3}, **params)
    assert sample_mixture(reg, {b: 3, a: 1}, **params) == result
    assert Counter(r["source"] for r in result["rows"]) == {a: 1, b: 3}
    report = result["report"]
    assert [
        report["by_source"][a][k]
        for k in ("raw", "train", "deduplicated", "eligible", "sampled")
    ] == [5, 4, 3, 2, 1]
    assert report["by_source"][a]["eligible_fraction_of_train"] == 0.5
    assert report["by_type"]["tool"]["sample_fraction"] == 0.75
    assert (report["sampled_sequence_tokens"], report["sampled_supervised_tokens"]) == (
        64,
        24,
    )
    assert report["actual_training_tokens"] is None
    with pytest.raises(ValueError, match="token budget"):
        sample_mixture(reg, {a: 1, b: 3}, max_sequence_tokens=63, **params)
    with pytest.raises(ValueError, match="per-source quotas"):
        sample_mixture(reg, {a: 3, b: 1}, **params)


@pytest.mark.parametrize("mode", ["uniform", "weighted"])
def test_seeded_sampling_adapter_and_missing_telemetry(mode):
    reg = DatasetRegistry()
    a = reg.register_synthetic("A", "v1", [example(i) for i in range(5)])
    b = reg.register_synthetic("B", "v1", [example(i) for i in range(5, 9)])

    def adapter(available, seed):
        assert available == {a: 5, b: 4} and seed == 42
        return {a: 0, b: 1}

    result = sample_mixture(
        reg, {a: 1, b: 1}, size=4, seed=42, mode=mode, weight_adapter=adapter
    )
    assert {r["id"] for r in result["rows"]} == {"5", "6", "7", "8"}
    assert result["report"]["sampled_sequence_tokens"] is None
    assert result["report"]["by_source"][a]["sampled"] == 0


@pytest.mark.parametrize(
    "conflict", [{"task_id": "task1"}, {"group_ids": ["g"]}, {"input": "Question 1"}]
)
def test_reject_cross_source_holdout_leakage_before_sampling(conflict):
    reg = DatasetRegistry()
    a = reg.register_synthetic("a", "v1", [example(1, group_ids=["g"])])
    b = reg.register_synthetic("b", "v1", [example(2, split="TEST", **conflict)])
    with pytest.raises(ValueError, match="Cross-split"):
        sample_mixture(reg, {a: 1, b: 0}, size=1, seed=0)


def test_unknown_quality_filtered_and_duplicates_prefer_better_label():
    reg = DatasetRegistry()
    key = reg.register_synthetic(
        "mock",
        "v1",
        [
            example(1, quality=None),
            example(2, quality=0.7),
            example(3, input="Question 2", difficulty="hard"),
        ],
    )
    out = sample_mixture(
        reg, {key: 1}, size=1, seed=3, min_quality=0.5, difficulties=["hard"]
    )
    assert out["rows"][0]["id"] == "3"
    acc = out["report"]["by_source"][key]
    assert (acc["raw"], acc["deduplicated"], acc["eligible"]) == (3, 2, 1)


def test_verified_historical_release_reloads_and_blocks_tampering(tmp_path):
    raw = {
        "candidate_id": "released",
        "task_id": "1",
        "split": "TRAIN",
        "disposition": "CORRECTED_POSITIVE",
        "source_sha256": "a" * 64,
        "group_ids": ["g"],
        "system_policy": "policy",
        "messages": [{"role": "assistant", "content": "ok"}],
    }
    data = tmp_path / "sft_dataset.jsonl"
    data.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "agentic-protocol-bridge-sft-manifest-v1",
                "leakage_and_quality_checks": {"passed": True},
                "files": {
                    "sft_dataset": {
                        "path": data.name,
                        "rows": 1,
                        "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    reg = DatasetRegistry(tmp_path)
    with pytest.raises(ValueError, match="manifest"):
        reg.register_release(
            "release", "v1", tmp_path, expected_manifest_sha256="0" * 64
        )
    key = reg.register_release(
        "release",
        "v1",
        tmp_path,
        expected_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    result = sample_mixture(reg, {key: 1}, size=1, seed=1)
    assert result["rows"][0]["messages"] == raw["messages"]
    assert result["rows"][0]["quality"] is None
    data.write_bytes(data.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        DatasetRegistry(tmp_path).read(key)


def test_zero_prior_source_can_be_activated_by_optimizer():
    registry = DatasetRegistry()
    a = registry.register_synthetic("a", "v1", [example(1)])
    b = registry.register_synthetic("b", "v1", [example(2, input="Question 1")])

    def switch(available, seed):
        assert available == {a: 1, b: 1}
        return {a: 0, b: 1}

    mixed = sample_mixture(
        registry, {a: 1, b: 0}, size=1, seed=4, weight_adapter=switch
    )
    assert mixed["rows"][0]["source"] == b


def test_measured_consumption_binds_run_mixture_and_microbatches(tmp_path):
    reg = DatasetRegistry()
    key = reg.register_synthetic("qa", "v1", [example(1)])
    mix = sample_mixture(reg, {key: 1}, size=1, seed=1)
    # Two actual exposures. Both batches supervise exactly one causal target.
    batches = [
        consumed_batch(i, [(key, "1")], [[0, 1, 1, 1]], [[-100, 8, -100, 9]])
        for i in range(2)
    ]
    log = {
        "schema_version": "sft-consumption-v1",
        "completed": True,
        "run_id": "train1",
        "selected_sha256": mix["report"]["selected_sha256"],
        "tokenizer_id": "fixture",
        "microbatch_count": 2,
        "microbatches": batches,
    }
    path = tmp_path / "trainer.json"

    def bind():
        path.write_bytes(json.dumps(log).encode())
        return with_training_consumption(
            mix,
            path,
            expected_log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            run_id="train1",
        )

    read = bind()
    assert (read["actual_training_tokens"], read["actual_supervised_tokens"]) == (6, 2)
    assert read["by_type"]["qa"]["actual_supervised_tokens"] == 2
    assert mix["report"]["actual_training_tokens"] is None
    log["microbatches"][1]["index"] = 0
    with pytest.raises(ValueError, match="microbatch"):
        bind()
    log["microbatches"][1]["index"] = 1
    log["selected_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="bind"):
        bind()


def test_synthetic_privacy_and_snapshot_integrity(tmp_path):
    reg = DatasetRegistry(tmp_path)
    for item in (
        {"target": "<think>private</think>ok"},
        {"metadata": {"api_key": "value"}},
        {"metadata": {"reasoning_content": "private"}},
        {"target": "Bearer credential-placeholder"},
    ):
        with pytest.raises(ValueError):
            reg.register_synthetic("fixture", "v1", [example(1, **item)])
    key = reg.register_synthetic("mock", "v1", [example(1)])
    (path,) = (tmp_path / "datasets").glob("*.json")
    snapshot = json.loads(path.read_bytes())
    snapshot["value"]["rows"][0]["quality"] = 0
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(ValueError, match="binding"):
        reg.read(key)


def test_text_corpus_persists_only_provenance_and_requires_source_splits(tmp_path):
    reg = DatasetRegistry(tmp_path)
    corpus = tmp_path / "qa.jsonl"

    def bind(row):
        corpus.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return reg.register_text_corpus(
            "qa",
            "1.0",
            corpus,
            source="published-qa@3",
            expected_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
        )

    with pytest.raises(ValueError, match="explicit split"):
        bind(example(1))
    key = bind(example(1, split="TRAIN"))
    (snapshot,) = (tmp_path / "datasets").glob("*.json")
    assert "Question 1" not in snapshot.read_text(encoding="utf-8")
    result = sample_mixture(reg, {key: 1}, size=1, seed=0)
    assert result["report"]["sources"][key]["origin"] == "published-qa@3"
    assert result["rows"][0]["target"] == "answer"
    corpus.write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256"):
        reg.read(key)
