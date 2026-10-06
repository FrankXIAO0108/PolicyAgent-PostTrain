"""Recover task batches without re-invoking completed samples or resetting API usage."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agent.api_backend import DeepSeekProposer
from contracts.api_budget import _budget
from contracts.provenance import ROOT
from contracts.request_ledger import RequestLedger
from evaluation import resumable_api


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Client:
    def __init__(self, interrupt=False):
        self.chat = NS(completions=self)
        self.requests = []
        self.interrupt = interrupt

    def create(self, **body):
        self.requests.append(deepcopy(body))
        if self.interrupt:
            raise KeyboardInterrupt()
        names = [call["function"]["name"] for message in body["messages"] for call in message.get("tool_calls", [])]
        name, args = next(((name, args) for name, args in [
            ("find_user_id_by_email", {"email": "aftersales@example.test"}),
            ("get_user_details", {"user_id": "ext_user"}),
            ("get_order_details", {"order_id": "#EXT001"}),
        ] if name not in names), ("return_delivered_order_items", {
            "order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"}))
        raw = {"id": "model-call", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        tool = NS(id=raw["id"], function=NS(**raw["function"]))
        choice = NS(finish_reason="tool_calls", message=NS(content=None, tool_calls=[tool]),
                    model_dump=lambda: {"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [raw]}})
        return NS(id="scripted-response", model="scripted-provider", choices=[choice],
                  usage=NS(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    config = read(ROOT / "configs/aftersales_deepseek_paired_20261004.json")
    protocol = read(ROOT / config["protocol"])
    first = protocol["episodes"][0]
    protocol["episodes"] = [first, deepcopy(first) | {"task_id": "extension:second"}]
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    config.update(protocol=str(protocol_path), max_calls=100, budget_usd=1)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    previous = tmp_path / "prior.json"
    previous.write_text(json.dumps({"calls": 10, "conservative_cost_usd": 0.1, "billing_unknown": False}))
    client = Client()
    created = []
    def make(config, policy, ledger):
        created.append(1)
        return DeepSeekProposer(config, client=client, request_ledger=ledger)
    monkeypatch.setattr(resumable_api, "_make_backend", make)
    return NS(config=config_path, prior=previous, output=tmp_path / "run", client=client, created=created)


def start(setup, *extra):
    return resumable_api.main(["--config", str(setup.config), "--output-dir", str(setup.output),
                               "--budget-ledger", str(setup.prior), "--execute", *extra])


def resume(setup, *extra):
    return resumable_api.main(["--output-dir", str(setup.output), "--resume", "--execute", *extra])


def test_pause_resume_reuses_completed_files_and_inherits_cost(setup):
    assert start(setup, "--max-new-tasks", "1") == 0
    first = read(setup.output / "latest.json")
    assert first["status"] == "PAUSED" and first["completed_tasks"] == 1
    assert first["calls"] == 14 and len(setup.client.requests) == 4
    completed = setup.output / "tasks/0/attempt-0001"
    original = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in completed.rglob("*") if p.is_file()}
    assert resume(setup) == 0
    final = read(setup.output / "latest.json")
    assert final["status"] == "COMPLETED" and final["completed_tasks"] == 2 and final["calls"] == 18
    assert len(setup.client.requests) == 8
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha for path, sha in original.items())
    assert len(list((setup.output / "invocations").glob("*.json"))) == 2
    assert resume(setup) == 0
    assert len(setup.created) == 2 and len(setup.client.requests) == 8  # Complete resume is fully offline.


def test_unsettled_request_blocks_resume_before_provider_construction(setup):
    setup.client.interrupt = True
    assert start(setup) == 2
    assert len(setup.client.requests) == 1
    report = read(setup.output / "latest.json")
    assert report["billing_unknown"] and report["calls"] == 11
    assert resume(setup) == 2
    assert len(setup.created) == 1 and len(setup.client.requests) == 1
    assert resumable_api.status(setup.output)["billing_unknown"]


def test_settled_interrupted_task_gets_new_attempt_not_fake_continuation(setup, monkeypatch):
    run = resumable_api._run_task
    def crash_after_raw(*args):
        run(*args)
        raise KeyboardInterrupt()  # Original artifacts exist, but completion transaction did not commit.
    monkeypatch.setattr(resumable_api, "_run_task", crash_after_raw)
    assert start(setup) == 2
    old = setup.output / "tasks/0/attempt-0001/0.episode.json"
    original = old.read_bytes()
    monkeypatch.setattr(resumable_api, "_run_task", run)
    assert resume(setup) == 0
    final = read(setup.output / "latest.json")
    assert final["calls"] == 22 and not final["billing_unknown"]
    assert old.read_bytes() == original
    assert (setup.output / "tasks/0/attempt-0002/0.episode.json").is_file()
    assert final["batch"]["tasks"][0]["attempts"][0]["status"] == "INTERRUPTED"


def test_stale_budget_json_cannot_hide_a_later_pending_request(setup):
    assert start(setup, "--max-new-tasks", "1") == 0
    frozen = read(setup.output / "run.json")["binding"]
    with RequestLedger(setup.output / "requests.sqlite3", binding=frozen, initial_budget=frozen["base_budget"],
                       max_calls=100, budget_usd=1, create=False) as ledger:
        ledger.begin({"messages": [], "model": "scripted-provider"}, reserve_usd=0.01)
    assert not read(setup.output / "latest.json")["billing_unknown"]  # Deliberately stale derived view.
    with pytest.raises(ValueError, match="billing"):
        _budget(read(setup.config), setup.output / "latest.json")


def test_durable_summary_cannot_downgrade_to_legacy_by_losing_ledger_reference(setup):
    assert start(setup, "--max-new-tasks", "1") == 0
    summary = read(setup.output / "latest.json")
    del summary["durable_ledger"]
    damaged = setup.output / "damaged_summary.json"
    damaged.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="durable"):
        _budget(read(setup.config), damaged)


def test_no_remaining_budget_pauses_without_starting_tasks_or_backend(setup):
    config = read(setup.config)
    config["max_calls"] = 10
    setup.config.write_text(json.dumps(config), encoding="utf-8")
    assert start(setup) == 0
    report = read(setup.output / "latest.json")
    assert report["status"] == "PAUSED_BUDGET" and report["calls"] == 10
    assert not setup.created and report["started_tasks_this_invocation"] == 0
    assert all(not task["attempts"] for task in report["batch"]["tasks"])
    assert resume(setup) == 0 and not setup.created


def test_positive_balance_too_small_for_first_request_does_not_complete_a_task(setup):
    config = read(setup.config)
    config["budget_usd"] = 0.000001
    setup.config.write_text(json.dumps(config), encoding="utf-8")
    setup.prior.write_text(json.dumps({"calls": 0, "conservative_cost_usd": 0, "billing_unknown": False}), encoding="utf-8")
    assert start(setup) == 0
    report = read(setup.output / "latest.json")
    assert report["status"] == "PAUSED_BUDGET" and report["calls"] == 0
    assert report["completed_tasks"] == 0 and report["runtime_errors"] == 0
    assert not setup.client.requests and report["started_tasks_this_invocation"] == 1
    assert report["batch"]["tasks"][0]["status"] == "INTERRUPTED"
    assert resume(setup) == 0 and len(setup.created) == 1
    assert read(setup.output / "latest.json")["started_tasks_this_invocation"] == 0
    assert resumable_api.status(setup.output)["status"] == "PAUSED_BUDGET"


def test_status_cannot_pair_tasks_with_a_different_run_ledger(setup, tmp_path):
    assert start(setup, "--max-new-tasks", "1") == 0
    from evaluation.resumable_store import BatchStore
    batch = BatchStore.read_snapshot(setup.output)
    with RequestLedger(tmp_path / "different.sqlite3", binding={"run_id": "unrelated"},
                       initial_budget={"calls": 0, "conservative_cost_usd": 0, "billing_unknown": False},
                       max_calls=100, budget_usd=1, create=True) as ledger:
        with pytest.raises(ValueError, match="identity"):
            resumable_api._summary(batch, ledger.snapshot(), setup.output)


def test_tampered_completed_artifact_prevents_skip_and_model_call(setup):
    assert start(setup, "--max-new-tasks", "1") == 0
    path = setup.output / "tasks/0/attempt-0001/0.episode.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError):
        resume(setup)
    assert len(setup.client.requests) == 4


def test_configuration_drift_is_rejected_before_backend(setup):
    assert start(setup, "--max-new-tasks", "1") == 0
    config = read(setup.config)
    config["temperature"] = 0.8
    setup.config.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="plan"):
        resume(setup)
    assert len(setup.created) == 1


def test_prepare_does_not_make_a_client_or_create_ledgers(setup):
    assert resumable_api.main(["--config", str(setup.config), "--output-dir", str(setup.output),
                               "--budget-ledger", str(setup.prior)]) == 0
    assert not setup.created and not (setup.output / "requests.sqlite3").exists()
    assert read(setup.output / "preparation.json")["status"] == "PREPARED"
