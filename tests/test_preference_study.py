import json

import pytest

from contracts.provenance import ROOT
from research_infra.preference_study import DEFAULT_CONFIG, main, verify_study
from research_infra.tracker import read_json, read_run, save_json, sha256


SFT = ROOT / "experiments/20261130_sft_mixture_cpu"
POOL = ROOT / "experiments/20261130_rsft_cpu_v1"


def smoke():
    cfg = read_json(DEFAULT_CONFIG)
    cfg.update(seeds=[7], rollout_initials=[50, 51], eval_initials=[96, 97])
    cfg["dpo"].update(pair_budget=4, batch_size=2, epochs=1)
    cfg["ppo"].update(rounds=1, batch_size=4, samples_per_prompt=2, update_epochs=2)
    return cfg


def argv(tmp_path, cfg):
    path = tmp_path / "config.json"
    save_json(path, cfg)
    return ["--config", str(path), "--source-study", str(SFT), "--pool-study", str(POOL), "--output", str(tmp_path / "out")]


@pytest.mark.parametrize(("change", "error"), [
    ({"source_comparison_sha256": "a" * 64}, "Source comparison hash"),
    ({"pool_comparison_sha256": "f" * 64}, "pool comparison hash"),
    ({"eval_initials": [20]}, "overlap source SFT"),
    ({"eval_initials": [71]}, "overlap the source RSFT"),
    ({"rollout_initials": [54, 89]}, "missing offline"),
    ({"seeds": [999]}, "Missing a requested checkpoint"),
])
def test_invalid_sources_never_launch(tmp_path, change, error):
    with pytest.raises(ValueError, match=error):
        main(argv(tmp_path, {**smoke(), **change}))
    assert not (tmp_path / "out").exists()


def test_unequal_optimizer_budgets(tmp_path):
    cfg = smoke()
    cfg["ppo"]["update_epochs"] = 3
    with pytest.raises(ValueError, match="equal optimizer step budgets"):
        main(argv(tmp_path, cfg))
    assert not (tmp_path / "out").exists()


def test_both_real_updates_frozen_control_and_artifacts(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    args = argv(tmp_path, smoke())
    output = tmp_path / "out"
    assert main(args) == 0
    report = verify_study(output)
    initials = set()
    for run in report["runs"]:
        path = output / "runs" / run["run_id"]
        raw = read_run(path)
        fitting = read_json(path / "training.json")
        initials.add(fitting["initial_actor_sha256"])
        m, values = run["variant"], run["values"]
        assert values["optimizer_steps"] == (0 if m == "frozen_student" else 2)
        assert values["before.task_count"] == values["after.task_count"] == 4
        assert (fitting["initial_actor_sha256"] != fitting["final_actor_sha256"]) == (m != "frozen_student")
        assert ("critic.safetensors" in raw["result"]["artifacts"]) == (m == "ppo")
        assert ("checkpoint/model.safetensors" in raw["result"]["artifacts"]) == (m != "frozen_student")
        if m == "ppo":
            row, = [json.loads(s) for s in (path / "updates.jsonl").read_bytes().splitlines()]
            assert values["fresh_rollouts"] == len(row["rollouts"]) == 8
            assert values["optimizer_response_token_exposures"] == 2 * row["sampled_tokens"]
            assert fitting["final_critic_sha256"] == row["critic_after_sha256"] != row["critic_before_sha256"]
        if m == "dpo":
            assert values["preference_pairs"] == 4 and values["fresh_rollouts"] == 0
            assert values["optimizer_response_token_exposures"] == 4 * 2 * 7
            assert len(read_json(path / "pairs.json")["pairs"]) == 4
    assert len(initials) == 1
    assert sha256(output / "input_config.json") == report["design"]["source"]["study_config_sha256"]
    with pytest.raises(FileExistsError):
        main(args)
    with (output / "input_config.json").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_study(output)
