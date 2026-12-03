from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pytest

from research_infra.replay import CounterTools, replay_episode
from research_infra.sft_counter import evaluate_policy, make_corpus
from research_infra.sft_lm import decode_generated, target_ids
from research_infra.trajectory import read_episodes


def decision(tokens):
    _, rows = make_corpus([1], [20])
    episodes, *_ = evaluate_policy(
        rows[:1], lambda prompt, budget: (tokens, *decode_generated(tokens)),
        lambda row: (0.0, len(target_ids(row["target"]))),
        run_id="r", model_name="counter-fixture", max_new_tokens=8,
    )
    return episodes[0]


def test_original_calls_vs_state_mismatches_and_decision_times():
    before = datetime.now(timezone.utc)
    ep = decision(target_ids("add -1"))
    after = datetime.now(timezone.utc)
    observed = [datetime.fromisoformat(s) for s in (ep.timestamp, ep.steps[0].timestamp)]
    assert all(t.utcoffset().total_seconds() == 0 for t in observed)
    assert before <= observed[0] <= observed[1] <= after
    row, = replay_episode(ep, 0)
    assert row["termination_reason"] == "GOAL_MISSED"
    assert row["status"] == "MATCH" and row["tool_reexecuted"] is True
    ep.steps[0].tool_result = {"value": 20}
    ep.steps[0].environment_state = {"value": 20}
    altered, = replay_episode(ep)
    assert altered["status"] == "MISMATCH" and altered["tool_reexecuted"] is True
    assert {d["path"] for d in altered["differences"]} == {"tool_result.value", "environment_state.value"}


@pytest.mark.parametrize("tokens", [
    list(b"add +1"), target_ids("set +1"), target_ids("add +2"), [255, 259],
    target_ids("ADD +1"), target_ids("add +1   "),
])
def test_rejected_outputs_are_not_executed_even_when_the_record_is_tampered(tokens, monkeypatch):
    ep = decision(tokens)

    def unexpected_call(*args):
        pytest.fail("A rejected model decision dispatched a tool")

    monkeypatch.setattr(CounterTools, "call", unexpected_call)
    row, = replay_episode(ep)
    assert row["status"] == "NOT_EXECUTED" and row["tool_reexecuted"] is False
    ep.steps[0].environment_state = {"value": 99}
    altered, = replay_episode(ep, 0)
    assert altered["status"] == "MISMATCH" and altered["tool_reexecuted"] is False
    assert altered["differences"] == [{"path": "environment_state.value", "agent": 20, "gold": 99}]


def test_sft_unknown_or_redacted_and_inconsistent_execution_evidence():
    ep = decision(target_ids("add +1"))
    ep.steps[0].tool_arguments["delta"] = 3
    row, = replay_episode(ep)
    assert row["status"] == "EXECUTION_ERROR" and row["tool_reexecuted"] is False
    ep.termination_reason = "UNKNOWN"
    assert replay_episode(ep)[0]["status"] == "RECORDED_ONLY"
    ep.termination_reason = "GOAL_REACHED"
    ep.payload_policy = "metadata-only"
    assert replay_episode(ep)[0]["status"] == "RECORDED_ONLY"
    ep.payload_policy = "counter-integers-v1"
    ep.steps[0].observation = None
    assert replay_episode(ep)[0]["status"] == "RECORDED_ONLY"


def test_all_archived_sft_counter_steps():
    root = Path(__file__).resolve().parents[1] / "experiments/20261130_sft_mixture_cpu/runs"
    counts = Counter()
    for stage in ("before", "after"):
        for path in root.glob(f"*/{stage}.jsonl"):
            for episode in read_episodes(path):
                row, = replay_episode(episode)
                counts[stage, row["status"], row["tool_reexecuted"]] += 1
    assert counts == {("before", "NOT_EXECUTED", False): 48, ("after", "NOT_EXECUTED", False): 12,
                      ("after", "MATCH", True): 36}
