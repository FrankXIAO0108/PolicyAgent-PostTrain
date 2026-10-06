"""Interactive API path with a fake proposer and the actual pinned Retail tools."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
from tau2.data_model.message import AssistantMessage

from agent import cli
from agent.runtime import action
from contracts.api_budget import _budget
from contracts.provenance import ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


OPENING = "My email is aftersales@example.test. Return ext_item_0 from #EXT001 to credit_card_ext."


def test_existing_live_config_is_usable_for_interactive_chat():
    config = cli._api_config(ROOT / "configs/aftersales_deepseek_paired_20261004.json")
    assert config["model"] == "deepseek-flash" and config["purpose"]


def return_proposals():
    return [action("find_user_id_by_email", email="aftersales@example.test"),
            action("get_user_details", user_id="ext_user"),
            action("get_order_details", order_id="#EXT001"),
            action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"],
                   payment_method_id="credit_card_ext")]


class FakeBackend:
    def __init__(self, config, proposals):
        self.config, self.proposals = config, iter(proposals)
        self.calls, self.estimated_cost, self.unknown_billing = 0, 0.0, False
        self.last_receipt = None

    def __call__(self, **kwargs):
        self.last_receipt = None
        if self.unknown_billing or self.calls >= self.config["max_calls"]:
            raise RuntimeError("Budget exhausted")
        self.calls += 1
        self.last_receipt = {"call_number": self.calls}
        proposal = next(self.proposals)
        if isinstance(proposal, BaseException):
            if isinstance(proposal, Exception):
                self.unknown_billing = True
            raise proposal
        self.estimated_cost += 0.001
        self.last_receipt["conservative_cost_usd"] = 0.001
        return proposal


@pytest.fixture
def setup(tmp_path, monkeypatch):
    config = read(ROOT / "configs/aftersales_deepseek_smoke_v1.json")
    config["max_calls"] = 95
    config_path = tmp_path / "config.json"
    write(config_path, config)
    ledger = tmp_path / "ledger.json"
    write(ledger, {"calls": 83, "conservative_cost_usd": 0.1393011, "billing_unknown": False})

    def configure(proposals, replies):
        backend = FakeBackend(config, proposals)
        monkeypatch.setattr(cli, "_api_backend", lambda config: backend)
        inputs = iter(replies)
        def user_input(prompt):
            value = next(inputs)
            if isinstance(value, BaseException):
                raise value
            return value
        monkeypatch.setattr("builtins.input", user_input)
        return backend

    # The real backend is replaced before any tested interaction; no credential is needed.
    configure([], [])
    return tmp_path, config_path, ledger, configure


def invoke(setup, name, *, resume=None, ledger=True):
    root, config, previous, _ = setup
    args = ["chat-api", "--config", str(config), "--output-dir", str(root / name)]
    if ledger:
        args += ["--budget-ledger", str(previous)]
    if resume:
        args += ["--resume", str(resume)]
    return cli.main(args), root / name


def test_chat_api_executes_real_return_and_keeps_cumulative_budget(setup):
    setup[3](return_proposals(), [OPENING, "yes", "/quit"])
    code, output = invoke(setup, "chat")
    assert code == 0
    raw, summary = read(output / "episode.json"), read(output / "summary.json")
    assert raw["final_state"]["orders"]["#EXT001"]["return_items"] == ["ext_item_0"]
    assert summary["status"] == "STOPPED" and summary["calls"] == 87
    assert summary["conservative_cost_usd"] == pytest.approx(0.1433011)
    writes = [row for row in raw["executions"] if row["call"]["name"] == "return_delivered_order_items"]
    assert len(writes) == 1 and writes[0]["executed"]
    assert writes[0]["precheck"] and writes[0]["readback"]
    assert read(output / "manifest.json")["backend"] == "deepseek_api"


def test_pause_resume_preserves_pending_confirmation_and_counter_without_new_api_call(setup):
    setup[3](return_proposals(), [OPENING, "/pause"])
    code, paused = invoke(setup, "paused")
    assert code == 0 and read(paused / "summary.json")["status"] == "PAUSED"
    sidecar = read(paused / "session.api_budget.json")
    assert sidecar["calls"] == 87
    assert sidecar["session_sha256"] == hashlib.sha256((paused / "session.json").read_bytes()).hexdigest()
    backend = setup[3]([], ["yes", "/quit"])
    code, resumed = invoke(setup, "resumed", resume=paused / "session.json", ledger=False)
    assert code == 0 and backend.calls == 87
    raw = read(resumed / "episode.json")
    assert raw["plans"][0]["status"] == "SUCCEEDED"
    assert raw["run_id"] == read(paused / "episode.json")["run_id"]
    assert read(resumed / "summary.json")["calls"] == 87
    assert (paused / "session.api_resume.json").exists()


def test_resume_new_model_calls_are_added_to_paused_history(setup):
    setup[3]([AssistantMessage.text("Which item?")], ["Hello", "/pause"])
    _, paused = invoke(setup, "paused")
    setup[3](return_proposals(), [OPENING, "yes", "/quit"])
    code, resumed = invoke(setup, "resumed", resume=paused / "session.json", ledger=False)
    assert code == 0 and read(resumed / "summary.json")["calls"] == 88
    assert len(read(resumed / "episode.json")["model_calls"]) == 5


@pytest.mark.parametrize("fault", ["missing", "tampered", "older_ledger"])
def test_resume_cannot_reset_missing_tampered_or_older_budget(setup, fault):
    setup[3]([AssistantMessage.text("Which item?")], ["Hello", "/pause"])
    _, paused = invoke(setup, "paused")
    sidecar = paused / "session.api_budget.json"
    if fault == "missing":
        sidecar.unlink()
    elif fault == "tampered":
        value = read(sidecar)
        value["calls"] = 0
        write(sidecar, value)
    setup[3]([], ["/quit"])
    code, failed = invoke(setup, "failed", resume=paused / "session.json", ledger=fault == "older_ledger")
    assert code == 2 and read(failed / "summary.json")["status"] == "FAILED"
    assert not (paused / "session.api_resume.json").exists()


def test_paused_snapshot_cannot_be_resumed_twice(setup):
    setup[3]([], ["/pause"])
    _, paused = invoke(setup, "paused")
    setup[3]([AssistantMessage.text("How can I help?")], ["Hello", "/quit"])
    assert invoke(setup, "resumed", resume=paused / "session.json", ledger=False)[0] == 0
    setup[3]([], ["/quit"])
    code, failed = invoke(setup, "duplicate", resume=paused / "session.json", ledger=False)
    assert code == 2 and read(failed / "summary.json")["error_stage"] == "budget"


def test_backend_initialization_failure_does_not_claim_checkpoint(setup, monkeypatch):
    setup[3]([], ["/pause"])
    _, paused = invoke(setup, "paused")
    def fail(config):
        raise RuntimeError("private initialization details")
    monkeypatch.setattr(cli, "_api_backend", fail)
    code, failed = invoke(setup, "failed", resume=paused / "session.json", ledger=False)
    assert code == 2 and not (paused / "session.api_resume.json").exists()
    summary = read(failed / "summary.json")
    assert summary["episode_saved"] and summary["calls"] == 83
    assert "private initialization details" not in (failed / "summary.json").read_text()


@pytest.mark.parametrize("failure", [KeyboardInterrupt(), RuntimeError("private provider details")])
def test_api_exception_or_interrupt_preserves_unknown_billing_and_episode(setup, failure):
    setup[3]([failure], [OPENING])
    code, output = invoke(setup, "interrupted")
    assert code == 2
    summary = read(output / "summary.json")
    assert summary["calls"] == 84 and summary["billing_unknown"] and summary["episode_saved"]
    assert "private provider details" not in (output / "summary.json").read_text()
    assert len(read(output / "episode.json")["model_calls"]) == 1


@pytest.mark.parametrize("ending", [EOFError(), KeyboardInterrupt()])
def test_input_interruption_with_no_request_keeps_known_budget(setup, ending):
    setup[3]([], [ending])
    code, output = invoke(setup, "interrupted")
    summary = read(output / "summary.json")
    assert code == 0 and summary["status"] == "INTERRUPTED"
    assert summary["calls"] == 83 and not summary["billing_unknown"]


def test_budget_summary_is_attempted_even_when_episode_cannot_be_saved(setup, monkeypatch):
    original = cli.save
    def selective_save(path, value):
        if path.name == "episode.json":
            raise OSError("simulated disk failure")
        return original(path, value)
    monkeypatch.setattr(cli, "save", selective_save)
    setup[3]([AssistantMessage.text("How can I help?")], ["Hello", "/quit"])
    code, output = invoke(setup, "save-failure")
    summary = read(output / "summary.json")
    assert code == 2 and summary["calls"] == 84 and not summary["episode_saved"]


def test_no_ledger_is_a_new_zero_based_session_and_old_chat_uses_same_loop(setup, monkeypatch):
    setup[3]([], ["/quit"])
    code, output = invoke(setup, "fresh", ledger=False)
    assert code == 0 and read(output / "summary.json")["calls"] == 0
    checkpoint = {"model": "mock-checkpoint", "temperature": 0.0}
    monkeypatch.setattr(cli, "checkpoint_config", lambda path: (checkpoint, {}))
    called = []
    monkeypatch.setattr(cli, "_interactive_loop", lambda *args, **kwargs: called.append(args[0]))
    cli.chat(setup[0] / "legacy", Path("unused.json"))
    assert len(called) == 1 and called[0].model == "mock-checkpoint"


def test_shared_budget_contract_imports_without_business_packages():
    script = '''
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'agent','evaluation','posttrain','tau2','src'}:
            raise AssertionError('Business import: ' + fullname)
sys.meta_path.insert(0, Block())
from contracts.api_budget import _number, _budget
assert _number(3, 'calls', integer=True) == 3
'''
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_evaluation_budget_compatibility_import_is_shared():
    from evaluation.api_smoke import _budget as legacy
    assert legacy is _budget
