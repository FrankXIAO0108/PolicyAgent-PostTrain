from copy import deepcopy
from pathlib import Path

import pytest

from research_infra.replay import replay_episode, run_mock_episode
from research_infra.trajectory import import_tau2, read_episodes, write_episodes


def run(prompt=""):
    return run_mock_episode(episode_id="ep", task_id="t", experiment_id="run", prompt=prompt)


def test_step_episode_replay_and_failure_location(tmp_path):
    ep = run()
    assert [s.step_success for s in ep.steps] == [True, False]
    assert run("[verify-delta]").reward == 1 and ep.reward == 0
    path = tmp_path / "raw.jsonl"
    write_episodes(path, [ep])
    saved, = read_episodes(path)
    assert ep == saved
    assert [r["status"] for r in replay_episode(saved)] == ["MATCH", "MATCH"]
    altered = deepcopy(saved)
    altered.steps[1].tool_result = {"value": 8}
    row, = replay_episode(altered, 1)
    assert row["status"] == "MISMATCH" and row["step_id"] == 1
    assert row["differences"] == [{"path": "tool_result.value", "agent": 1, "gold": 8}]
    assert replay_episode(saved, 1)[0]["status"] == "MATCH"
    with pytest.raises(ValueError, match="out of range"):
        replay_episode(saved, -1)


def test_recorded_only_and_non_demo_payload_blocked(tmp_path):
    ep = run()
    ep.payload_policy = "metadata-only"
    assert [r["status"] for r in replay_episode(ep)] == ["RECORDED_ONLY"] * 2
    ep.payload_policy = "counter-integers-v1"
    ep.steps[0].observation = {"password": "PRIVATE"}
    with pytest.raises(ValueError, match="non-counter"):
        write_episodes(tmp_path / "invalid.jsonl", [ep])
    assert not list(tmp_path.iterdir())


def test_actual_trial1_tool_replay_is_source_bound(tmp_path, capfd):
    raw = Path(__file__).resolve().parents[1] / "experiments/20260722_110504_retail_baseline20_trial1_deepseek/task_59/returned_results.json"
    ep = import_tau2(raw)
    first = next(s.step_id for s in ep.steps if s.action == "tool")
    row, = replay_episode(ep, first, source_path=raw)
    assert row["step_id"] == first and row["status"] == "MATCH"
    assert len(row["recorded_result_sha256"]) == 64 and row["replayed_state_changes"] == 0
    assert row["source_sha256"] == ep.source_sha256
    full = replay_episode(ep, source_path=raw)
    assert full[first] == row and len(full) == len(ep.steps)
    capture = capfd.readouterr()
    assert "payment_history=" not in capture.err + capture.out
    assert "credit_card_" not in capture.err + capture.out
    altered = tmp_path / "altered.json"
    altered.write_bytes(raw.read_bytes() + b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        replay_episode(ep, source_path=altered)
