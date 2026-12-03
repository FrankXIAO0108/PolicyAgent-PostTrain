"""Acceptance checks against frozen input receipts through the public research commands."""
from collections import Counter
import gzip
import hashlib
import json
from math import fsum
from pathlib import Path

import pytest

from research_infra.__main__ import main
from research_infra.evaluation import evaluate
from research_infra.trajectory import import_tau2, read_episodes


ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "experiments/20260722_110504_retail_baseline20_trial1_deepseek"
GOALBENCH = ROOT / "experiments/20261201_retail_factors_v1"
# (terminal successes, dispatched tool calls, intercepted receipts, unavailable proposals, messages)
EXPECTED = {
    "tool/runs/70417c54e6c440e987700afeb549fa8a": (19, 72, 4, 0, 54),
    "tool/runs/6455caeb1cc344a5a94c712d3768f8e7": (17, 69, 4, 2, 51),
    "agent_role/runs/9daf6353046d4fe2bbe30a9e5b496416": (19, 72, 4, 0, 54),
    "agent_role/runs/27e0a800e4794d2e8ad98ef7e16b7c1e": (18, 71, 4, 0, 63),
}


def cli(args, capsys):
    assert main([str(arg) for arg in args]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("run", EXPECTED)
def test_goalbench_public_queries_preserve_scope_and_privacy(run, tmp_path, capsys):
    successes, dispatched, intercepted, unavailable, messages = EXPECTED[run]
    path = GOALBENCH / run / "retail_episodes.jsonl.gz"
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    native = [json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")]
    projected = tmp_path / "projected.jsonl"
    query = cli(["query", path, "--output", projected], capsys)
    rows = read_episodes(projected)
    assert len(query) == len(rows) == len(native) == 20
    assert len({ep.episode_id for ep in rows}) == 20
    receipts = Counter()
    for line, (item, ep) in enumerate(zip(native, rows, strict=True), 1):
        assert ep.task_id == query[line - 1]["task_id"] == item["episode"]["task_id"]
        assert ep.source_sha256 == query[line - 1]["source_sha256"] == fingerprint
        assert ep.source_line == line and ep.source_pointer == "/episode"
        assert ep.review_status == "PROVISIONAL"
        assert ep.native_checks == {k: v["status"] for k, v in item["score"]["checks"].items()}
        for step in ep.steps:
            receipts[step.execution if step.action == "tool" else "message"] += 1
            assert step.source_pointer.startswith("/episode/trace/")
            assert step.observation is step.tool_arguments is step.tool_result is step.environment_state is None
            assert step.step_success is None
    assert receipts["executed"] == dispatched and receipts["intercepted"] == intercepted
    assert receipts["unavailable"] == unavailable and receipts["message"] == messages
    exported = projected.read_text(encoding="utf-8")
    assert "@example.test" not in exported and '"initial_state"' not in exported and '"final_state"' not in exported
    groups = cli(["evaluate", projected], capsys)
    assert sum(g["metrics"]["task_success_rate"]["numerator"] for g in groups) == successes
    assert sum(g["metrics"]["task_success_rate"]["denominator"] for g in groups) == 20
    assert all(g["metrics"]["step_success_rate"]["value"] is None for g in groups)
    findings = cli(["failures", path], capsys)["candidates"]
    assert {f["task_id"] for f in findings} == {e.task_id for e in rows if e.task_success is False}
    assert all(f["status"] == "PENDING_REVIEW" and f["source_sha256"] == fingerprint for f in findings)


@pytest.mark.parametrize("run", EXPECTED)
def test_goalbench_cli_reexecutes_only_recorded_dispatches(run, capsys):
    pytest.importorskip("tau2")
    _, dispatched, intercepted, unavailable, messages = EXPECTED[run]
    path = GOALBENCH / run / "retail_episodes.jsonl.gz"
    results = cli(["replay", path], capsys)
    expected = Counter(MATCH=dispatched, NOT_EXECUTED=intercepted + unavailable, RECORDED_ONLY=messages)
    assert Counter(r["status"] for r in results) == expected
    assert sum(r["tool_reexecuted"] for r in results) == dispatched
    assert all(r["differences"] == [] for r in results)
    assert all("result" not in r and "before" not in r and "after" not in r for r in results)


def test_trial1_reconciles_role_cost_receipts_and_only_billable_agent_calls():
    summary = json.loads((TRIAL / "baseline_summary.json").read_bytes())
    paths = [TRIAL / f"task_{t['task_id']}/returned_results.json" for t in summary["tasks"]]
    episodes = [import_tau2(path) for path in paths]
    metrics = evaluate(episodes)
    assert len(episodes) == 20 and metrics["task_success_rate"]["numerator"] == 16
    for role in ("agent", "user", "judge"):
        value = metrics[f"{role}_cost_usd"]
        assert value["denominator"] == 20 and value["missing"] == 0
        assert value["value"] == pytest.approx(summary[f"total_{role}_cost_usd"], abs=1e-15)
    actual = [json.loads(path.read_bytes())["simulations"][0] for path in paths]
    agent_messages = [m for sim in actual for m in sim["messages"] if m["role"] == "assistant"]
    usage = [m["usage"] for m in agent_messages if m.get("usage") is not None]
    assert len(agent_messages) == 230 and len(usage) == 210
    for key, field, total in (("input_tokens", "prompt_tokens", 1540185),
                              ("output_tokens", "completion_tokens", 35384)):
        assert metrics[key]["provider_coverage"] == {
            "scope": "tau2 agent messages with role accounting", "eligible_calls": 210, "measured_calls": 210,
            "observed_subtotal": total, "excluded_fixed_openers": 20,
        }
        assert metrics[key]["value"] == sum(u[field] for u in usage) == total
    assert metrics["execution_cost_usd"]["value"] == pytest.approx(
        fsum(metrics[f"{role}_cost_usd"]["value"] for role in ("agent", "user", "judge")), abs=1e-15)
    assert metrics["execution_cost_usd"]["value"] == pytest.approx(0.0447107304, abs=1e-15)


def test_incomplete_receipts_preserve_partial_measurements(tmp_path):
    envelope = json.loads((TRIAL / "task_59/returned_results.json").read_bytes())
    messages = envelope["simulations"][0]["messages"]
    selected = next(m["usage"] for m in messages if m["role"] == "assistant" and m.get("usage"))
    del selected["prompt_tokens"]
    source = tmp_path / "unaccompanied.json"
    source.write_text(json.dumps(envelope), encoding="utf-8")
    episode = import_tau2(source)
    assert episode.cost_usd is None and episode.accounting.judge_cost_usd is None
    assert episode.accounting.agent_cost_usd is not None and episode.accounting.user_cost_usd is not None
    assert episode.input_tokens is None and episode.output_tokens > 0
    coverage = evaluate([episode])["input_tokens"]["provider_coverage"]
    assert coverage["eligible_calls"] == coverage["measured_calls"] + 1 and coverage["observed_subtotal"] > 0
