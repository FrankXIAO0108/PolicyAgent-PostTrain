import json

import pytest

from research_infra.credit import Token
from research_infra.credit_study import DEFAULT_CONFIG, allocate, main, run_credit_study, verify_credit_study
from research_infra.sft_lm import EOS
from research_infra.tracker import read_json, save_json


def example(eid, success):
    tokens = [Token(eid, 0, "a", pos, token, True, "fixture") for pos, token in enumerate([48, 49, EOS])]
    return {"episode_id": eid, "action_id": "a", "task_id": eid, "task_success": success,
            "outcome_reward": float(success), "tokens": tokens}


def test_signed_credit_conserves_positive_and_negative_rewards():
    source = [("s", [example("e", True), example("f", False)])]
    rows, metrics = allocate(source, "episode")
    assert [r["token_rewards"] for r in rows] == [[None, None, 1], [None, None, -1]]
    assert metrics["eos_absolute_credit_fraction"] == 1
    uniform, values = allocate(source, "action")
    assert uniform[0]["token_rewards"] == [1 / 3] * 3
    assert uniform[1]["token_rewards"] == [-1 / 3] * 3
    assert values["eos_absolute_credit_fraction"] == pytest.approx(1 / 3)
    assert values["max_reward_conservation_error"] == 0 and values["task_success_rate"] == .5
    with pytest.raises(ValueError, match="Duplicate"):
        allocate(source * 2, "action")


def test_wrong_dataset_digest_is_rejected_before_dispatch(tmp_path):
    config = read_json(DEFAULT_CONFIG)
    config["source_study"] = str((DEFAULT_CONFIG.parent / config["source_study"]).resolve())
    config["source_comparison_sha256"] = "0" * 64
    path = tmp_path / "wrong.json"
    save_json(path, config)
    with pytest.raises(ValueError, match="hash mismatch"):
        run_credit_study(path, tmp_path / "out", command=["test"])
    assert not (tmp_path / "out").exists()


def test_frozen_sft_credit_end_to_end(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    out = tmp_path / "ablation"
    assert main(["--config", str(DEFAULT_CONFIG), "--output", str(out)]) == 0
    assert main(["--verify", str(out)]) == 0
    report = read_json(out / "report/comparison.json")
    results = {r["variant"]: r["values"] for r in report["runs"]}
    for metrics in results.values():
        assert (metrics["episodes"], metrics["generated_tokens"], metrics["task_success_rate"]) == (48, 336, 18 / 48)
    assert results["episode"]["credited_tokens"] == 48 and results["action"]["credited_tokens"] == 336
    assert results["action"]["eos_absolute_credit_fraction"] == pytest.approx(1 / 7)
    evidence = out / "token_evidence.jsonl"
    row = json.loads(evidence.read_bytes().splitlines()[0])
    assert row["tokens"][0]["logprob"] is not None and row["tokens"][0]["loss"] is None
    with evidence.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="Shared credit-study evidence hash mismatch"):
        verify_credit_study(out)
