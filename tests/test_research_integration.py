import json
from pathlib import Path

import pytest

from research_infra.__main__ import main
from research_infra.tracker import read_json, read_run


ROOT = Path(__file__).resolve().parents[1]


def test_user_commands_run_to_evidence(tmp_path, capsys):
    out = tmp_path / "study"
    args = ["demo", "--config", str(ROOT / "configs/research_counter_v1.json"), "--output", str(out)]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["runs"], summary["episodes"]) == (4, 8)
    reports = read_json(out / "report/comparison.json")
    assert {"comparison.json", "comparison.md", "comparison.csv", "results.html"} == {
        f.name for f in (out / "report").iterdir()}
    for row in reports["runs"]:
        path = out / "runs" / row["run_id"]
        expected = row["variant"] == "verify"
        result = read_run(path)["result"]
        assert result["cost_usd"] == 0 and result["metrics"]["output_tokens"] is None
        metrics = read_json(path / "evaluation.json")["metrics"]
        assert metrics["task_success_rate"]["numerator"] == (2 if expected else 1)
        assert metrics["step_success_rate"]["numerator"] == (4 if expected else 3)
        assert metrics["average_steps"]["value"] == 2
        assert metrics["unauthorized_action_rate"]["denominator"] == 2
        assert read_json(path / "rewards.json")["summary"]["mean"] == (1 if expected else .625)
        cases = read_json(path / "failures.json")["candidates"]
        assert len(cases) == (0 if expected else 1)
        if cases:
            assert (cases[0]["task_id"], cases[0]["step_id"], cases[0]["status"]) == ("plus-three", 1, "PENDING_REVIEW")
        credits = read_json(path / "credit.json")["episodes"]
        for tokens, ep in zip(credits, read_json(path / "rewards.json")["episodes"], strict=True):
            assert all(t["logprob"] is None and t["loss"] is None for t in tokens)
            for step in ep["step_rewards"]:
                observed = [t["reward"] for t in tokens if t["step_id"] == step["step_id"] and t["mask"]]
                assert sum(observed) == pytest.approx(step["reward"])
    assert main(["history", "--root", str(out / "runs"), "--status", "COMPLETED"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 4
    assert main(["query", str(path / "episodes.jsonl"), "--task-id", "plus-three",
                 "--output", str(tmp_path / "selected.jsonl")]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
    assert main(["replay", str(tmp_path / "selected.jsonl"), "--step-id", "1"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["status"] == "MATCH"
    base = next(r for r in reports["runs"] if r["variant"] == "baseline")
    scored = tmp_path / "reward-study"
    assert main(["reward-ablation", str(out / "runs" / base["run_id"] / "episodes.jsonl"),
                 "--output", str(scored)]) == 0
    rescored = read_json(scored / "report/comparison.json")["runs"]
    assert {r["variant"]: r["values"]["mean_reward"] for r in rescored} == {
        "terminal": .5, "terminal_and_state": .625}
    assert all(read_json(scored / "runs" / r["run_id"] / "result.json")["cost_usd"] == 0 for r in rescored)
    with pytest.raises(FileExistsError):
        main(args)
