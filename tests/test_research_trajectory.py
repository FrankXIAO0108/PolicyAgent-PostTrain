import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from research_infra.trajectory import Episode, Step, import_tau2, read_episodes, write_episodes

ROOT = Path(__file__).resolve().parents[1]


def example():
    return Episode(experiment_id="r", episode_id="e", task_id="1", model_name="m",
                   benchmark="local", task_category="read", steps=[
                       Step(step_id=0, action_id="a", action="tool", tool_name="lookup",
                            observation={"secret": "PRIVATE"}, tool_arguments={"email": "PRIVATE"},
                            tool_result={"nested": {"key": "PRIVATE"}})])


def test_jsonl_allowlist_identity_and_immutable_export(tmp_path):
    path = tmp_path / "episode.jsonl"
    ep = example()
    write_episodes(path, [ep])
    assert "PRIVATE" not in path.read_text()
    assert read_episodes(path, task_id="1")[0].steps[0].tool_name == "lookup"
    assert read_episodes(path, model_name="unseen") == []
    with pytest.raises(FileExistsError):
        write_episodes(path, [ep])
    dest = tmp_path / "bad.jsonl"
    with pytest.raises(ValueError, match="duplicate"):
        write_episodes(dest, [ep, ep])
    assert not dest.exists()
    ep.steps[0].step_id = 2
    with pytest.raises(ValidationError, match="zero-based"):
        write_episodes(dest, [ep])
    assert not dest.exists()


def test_frozen_trial1_and_legacy_are_read_only(tmp_path):
    raw = ROOT / "experiments/20260722_110504_retail_baseline20_trial1_deepseek/task_59/returned_results.json"
    ep = import_tau2(raw, experiment_id="trial1")
    data = json.loads(raw.read_bytes())
    assert ep.episode_id == data["simulations"][0]["id"]
    assert ep.task_id == "59" and ep.task_success is False and ep.reward == 0
    assert ep.model_name == data["info"]["agent_info"]["llm"]
    assert ep.source_pointer == "/simulations/0" and len(ep.source_sha256) == 64
    assert all(s.step_success is None and s.observation is None for s in ep.steps)
    target = tmp_path / "projection.jsonl"
    write_episodes(target, [ep])
    assert read_episodes(target) == [ep]
    old = read_episodes(ROOT / "data/trajectory/retail_baseline20_trial1.jsonl", task_id="59")
    assert len(old) == 1 and old[0].source_line > 0 and old[0].task_success is None


def test_unknown_version_or_invalid_check(tmp_path):
    row = example().model_dump()
    path = tmp_path / "bad.jsonl"
    row["schema_version"] = "research-episode-v999"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="line 1"):
        read_episodes(path)
    with pytest.raises(ValidationError):
        Step(step_id=0, action_id="a", action="message", step_success="false")


def test_registered_payload_whitelist(tmp_path):
    value = example().model_dump()
    value.update(payload_policy="approved-fields-v1",
                 payload_profile={"version": "catalog-v1", "fields": {
                     "tool_arguments": {"limit": "integer"}, "tool_result": {"status": ["FOUND", "EMPTY"]}}})
    step = value["steps"][0]
    step["tool_arguments"] = {"limit": 3, "email": "private"}
    step["tool_result"] = {"status": "FOUND", "content": "private"}
    path = tmp_path / "safe.jsonl"
    write_episodes(path, [Episode.model_validate(value)])
    stored = read_episodes(path)[0].steps[0]
    assert stored.tool_arguments == {"limit": 3} and stored.tool_result == {"status": "FOUND"}
    assert "private" not in path.read_text()
    step["tool_result"]["status"] = "unexpected"
    with pytest.raises(ValueError, match="outside payload"):
        write_episodes(tmp_path / "invalid.jsonl", [Episode.model_validate(value)])
