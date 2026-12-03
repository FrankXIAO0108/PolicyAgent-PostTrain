import json
from copy import deepcopy

import pytest

from contracts.provenance import ROOT
from research_infra.ppo_cpu import score_ppo_reward
from research_infra.ppo_reward_study import DEFAULT_CONFIG, _audit_updates, main, verify_study
from research_infra.replay import CounterTools
from research_infra.sft_counter import _execute
from research_infra.tracker import read_json, save_json


@pytest.mark.parametrize(("text", "ended", "expected"), [
    ("add +1", True, (1., 1.)), ("add -1", True, (-1., 0.)),
    ("ddd +1", True, (-1., -1.)), ("add +1", False, (-1., -1.)),
])
def test_reward_evidence_and_legacy_scale(text, ended, expected):
    step, _, success = _execute(CounterTools(2), 3, text, ended, over_budget=False)
    base, shaped = [score_ppo_reward("e", "t", success, step.model_dump(), recipe)
                    for recipe in (None, {"weights": {"task_completion": 1., "executable_command": 1.}})]
    assert (base["training_reward"], shaped["training_reward"]) == expected
    component = shaped["components"]["executable_command"]
    assert component["inputs"]["0"]["command_executed"] is (step.tool_result is not None)
    assert component["weight"] == 1 and component["version"] == "1"
    assert base["reward_config_sha256"] != shaped["reward_config_sha256"]
    with pytest.raises(ValueError, match="unavailable"):
        score_ppo_reward("e", "t", success, step.model_dump(), {"weights": {"evidence_grounding": 1}})


def test_real_ppo_two_recipes_and_reward_replay(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = read_json(DEFAULT_CONFIG)
    cfg.update(seeds=[7], rollout_initials=[80, 81], eval_initials=[82], source_study=str(ROOT / "experiments/20261130_sft_mixture_cpu"))
    cfg["ppo"].update(rounds=1, batch_size=4, samples_per_prompt=4, update_epochs=2)
    path, out = tmp_path / "config.json", tmp_path / "study"
    save_json(path, cfg)
    assert main(["--config", str(path), "--output", str(out)]) == 0
    report = verify_study(out)
    assert report["design"]["factors"] == ["reward.recipe"]
    version_pairs, events = [], {}
    for entry in report["runs"]:
        directory = out / "runs" / entry["run_id"]
        fitted = read_json(directory / "training.json")
        version_pairs.append((fitted["initial_actor_sha256"], fitted["final_actor_sha256"]))
        rounds = [json.loads(line) for line in (directory / "updates.jsonl").read_bytes().splitlines()]
        events[entry["variant"]] = rounds[0]["rollouts"]
        assert entry["values"]["optimizer_steps"] == 2 and entry["values"]["after.task_count"] == 2
        tampered = deepcopy(rounds)
        tampered[0]["rollouts"][0]["reward"] += 1
        with pytest.raises(ValueError, match="Reward evidence"):
            _audit_updates(tampered, cfg["recipes"][entry["variant"]])
    assert version_pairs[0][0] == version_pairs[1][0] and version_pairs[0][1] != version_pairs[1][1]
    paired = list(zip(events["terminal"], events["terminal_and_execution"], strict=True))
    assert all(x["generated_ids"] == y["generated_ids"] for x, y in paired)
    assert any(x["reward"] == -1 and y["reward"] == 0 for x, y in paired)
