"""Offline plan/ledger tests: no provider client or credentials are used."""
import hashlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from evaluation import api_smoke


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    config_path, protocol_path = tmp_path / "config.json", tmp_path / "protocol.json"
    config = read(api_smoke.ROOT / "configs/aftersales_deepseek_smoke_v1.json")
    protocol = read(api_smoke.ROOT / config["protocol"])
    config["protocol"] = str(protocol_path)
    write(config_path, config)
    write(protocol_path, protocol)
    ledger = tmp_path / "previous.json"
    write(ledger, {"calls": 47, "conservative_cost_usd": 0.0784815, "billing_unknown": False})
    source = tmp_path / "source.py"
    source.write_text("version = 1\n", encoding="utf-8")

    def provenance(value):
        return {"project_commit": "project-commit", "upstream_commit": "upstream-commit",
                "config": value, "config_sha256": api_smoke.digest(value),
                "policy_path": "test-policy.md",
                "sources_sha256": {str(source): hashlib.sha256(source.read_bytes()).hexdigest()},
                "working_tree_status": "dirty"}

    def forbidden(*args, **kwargs):
        raise AssertionError("A provider backend must never be created by this offline test")

    monkeypatch.setattr(api_smoke, "provenance", provenance)
    monkeypatch.setattr(api_smoke, "_make_backend", forbidden)
    monkeypatch.setattr(api_smoke, "_run_batch", forbidden)
    getitem = os._Environ.__getitem__

    def no_credentials(environ, key):
        if key == "DEEPSEEK_API_KEY":
            raise AssertionError("Preparation must not inspect credential values")
        return getitem(environ, key)

    monkeypatch.setattr(os._Environ, "__getitem__", no_credentials)
    return SimpleNamespace(root=tmp_path, config=config_path, protocol=protocol_path, ledger=ledger, source=source)


def run(setup, directory, *extra, ledger=True):
    output = setup.root / directory
    args = ["--config", str(setup.config), "--output-dir", str(output)]
    if ledger:
        args += ["--budget-ledger", str(setup.ledger)]
    return api_smoke.main([*args, *extra]), output


def test_preparation_is_offline_and_lists_exact_pairs_and_remaining_budget(setup):
    code, output = run(setup, "prepared")
    assert code == 0
    plan = read(output / "plan.json")
    assert [(row["task_id"], row["variant"]) for row in plan["runs"]] == [
        ("extension:api_return", "baseline"), ("extension:api_change", "baseline"),
        ("extension:api_return", "controlled"), ("extension:api_change", "controlled")]
    assert plan["episodes"] == 4 and plan["paired"]
    assert all(row["max_steps"] == 12 for row in plan["runs"])
    assert plan["budget"]["calls"] == 47
    assert plan["request_limit_this_run"] == plan["budget"]["remaining_calls"] == 1
    assert plan["budget"]["remaining_budget_usd"] == pytest.approx(0.9215185)
    assert not plan["credential_checked"] and plan["credential_present"] is None
    assert not plan["executed"]
    assert plan["binding"]["sources_sha256"][str(setup.source)]
    assert read(output / "summary.json")["status"] == "PREPARED"
    assert read(output / "manifest.json")["command_argv"][0] == "evaluation.api_smoke"


def test_existing_subset_and_no_ledger_options_remain_supported(setup):
    code, output = run(setup, "subset", "--variants", "controlled", "--task", "extension:api_change", ledger=False)
    assert code == 0
    plan = read(output / "plan.json")
    assert plan["runs"] == [{"task_id": "extension:api_change", "variant": "controlled", "max_steps": 12}]
    assert not plan["paired"] and plan["request_limit_this_run"] == 48


@pytest.mark.parametrize("field,value", [
    ("calls", -1), ("calls", float("nan")), ("calls", 1.5), ("calls", True), ("calls", 49),
    ("conservative_cost_usd", -0.1), ("conservative_cost_usd", float("nan")),
    ("conservative_cost_usd", float("inf")), ("conservative_cost_usd", 1.01),
    ("billing_unknown", True), ("billing_unknown", None),
])
def test_invalid_history_never_reaches_backend_and_keeps_failure_summary(setup, field, value):
    previous = read(setup.ledger)
    previous[field] = value
    write(setup.ledger, previous)
    code, output = run(setup, "invalid", "--execute")
    assert code == 2
    summary = read(output / "summary.json")
    assert summary["status"] == "FAILED" and summary["error_stage"] == "prepare"
    assert not summary["executed"] and summary["calls"] is None


@pytest.mark.parametrize("change", ["config", "protocol", "source", "ledger", "plan", "selection"])
def test_frozen_plan_rejects_drift_before_backend_creation(setup, change):
    _, output = run(setup, "prepared")
    plan_path = output / "plan.json"
    if change == "source":
        setup.source.write_text("version = 2\n", encoding="utf-8")
    elif change != "selection":
        path = plan_path if change == "plan" else getattr(setup, change)
        value = read(path)
        if change == "config":
            value["temperature"] = 0.3
        elif change == "protocol":
            value["episodes"][0]["opening"] += " Changed."
        elif change == "ledger":
            value["calls"] = 48
        else:
            value["runs"][0]["task_id"] = "extension:tampered"
        write(path, value)
    extra = ["--variants", "controlled"] if change == "selection" else []
    code, output = run(setup, "execution", "--execute", "--prepared-plan", str(plan_path), *extra)
    assert code == 2
    summary = read(output / "summary.json")
    assert summary["error_stage"] == "verify_plan" and not summary["executed"]
    assert summary["calls"] == (48 if change == "ledger" else 47)


def test_same_prepared_plan_executes_with_only_a_fake_backend(setup, monkeypatch):
    _, prepared = run(setup, "prepared")
    backend = SimpleNamespace(calls=0, estimated_cost=0.0, unknown_billing=False)
    monkeypatch.setattr(api_smoke, "_make_backend", lambda config, policy: backend)
    observed = []

    def batch(protocol, config, binding, output, *, variant, proposer):
        assert proposer.calls == 47 and proposer.estimated_cost == pytest.approx(0.0784815)
        observed.append(variant)
        return {"runtime_errors": 0, "variant": variant}

    monkeypatch.setattr(api_smoke, "_run_batch", batch)
    code, output = run(setup, "execution", "--execute", "--prepared-plan", str(prepared / "plan.json"))
    assert code == 0 and observed == ["baseline", "controlled"]
    summary = read(output / "summary.json")
    assert summary["status"] == "COMPLETED" and summary["calls"] == 47
    assert summary["plan_sha256"] == read(prepared / "plan.json")["plan_sha256"]


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_exception_keeps_cumulative_spend_completed_variants_and_no_exception_text(setup, monkeypatch, failure):
    backend = SimpleNamespace(calls=0, estimated_cost=0.0, unknown_billing=False)
    monkeypatch.setattr(api_smoke, "_make_backend", lambda config, policy: backend)

    def batch(*args, variant, proposer):
        if variant == "baseline":
            return {"runtime_errors": 0, "variant": variant}
        proposer.calls += 1
        proposer.estimated_cost += 0.002
        proposer.unknown_billing = failure is RuntimeError
        raise failure("Do not serialize provider diagnostic material")

    monkeypatch.setattr(api_smoke, "_run_batch", batch)
    code, output = run(setup, "execution", "--execute")
    assert code == 2
    summary = read(output / "summary.json")
    assert summary["calls"] == 48 and summary["conservative_cost_usd"] == pytest.approx(0.0804815)
    assert summary["billing_unknown"] and summary["error_stage"] == "execute"
    assert summary["results"] == [{"runtime_errors": 0, "variant": "baseline"}]
    assert "provider diagnostic" not in (output / "summary.json").read_text()


def test_backend_initialization_failure_keeps_known_prior_budget(setup, monkeypatch):
    def fail(config, policy):
        raise RuntimeError("Do not serialize initialization details")

    monkeypatch.setattr(api_smoke, "_make_backend", fail)
    code, output = run(setup, "execution", "--execute")
    assert code == 2
    summary = read(output / "summary.json")
    assert summary["error_stage"] == "initialize_backend" and summary["calls"] == 47
    assert not summary["executed"] and not summary["billing_unknown"]


def test_interruption_after_usage_before_cost_accounting_is_still_unknown(setup, monkeypatch):
    backend = SimpleNamespace(calls=0, estimated_cost=0.0, unknown_billing=False,
                              last_receipt={"response": {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}})
    monkeypatch.setattr(api_smoke, "_make_backend", lambda config, policy: backend)

    def interrupted(*args, **kwargs):
        backend.calls += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(api_smoke, "_run_batch", interrupted)
    code, output = run(setup, "execution", "--execute")
    summary = read(output / "summary.json")
    assert code == 2 and summary["billing_unknown"]
    assert summary["calls"] == 48 and summary["conservative_cost_usd"] == pytest.approx(0.0784815)


@pytest.mark.parametrize("value", [-1, 0, float("nan"), float("inf")])
def test_invalid_conservative_price_cannot_prepare_a_budget(setup, value):
    config = read(setup.config)
    config["conservative_input_usd_per_million"] = value
    write(setup.config, config)
    code, output = run(setup, "invalid-price")
    assert code == 2
    assert read(output / "summary.json")["status"] == "FAILED"


def test_exhausted_history_can_be_reviewed_but_does_not_initialize_backend(setup):
    previous = read(setup.ledger)
    previous["calls"] = 48
    write(setup.ledger, previous)
    code, output = run(setup, "prepared")
    assert code == 0 and read(output / "plan.json")["request_limit_this_run"] == 0
    code, output = run(setup, "execution", "--execute")
    assert code == 2
    assert read(output / "summary.json")["calls"] == 48


def test_existing_output_is_not_overwritten(setup):
    _, output = run(setup, "prepared")
    original = (output / "plan.json").read_bytes()
    with pytest.raises(FileExistsError):
        run(setup, "prepared")
    assert (output / "plan.json").read_bytes() == original


def test_real_provenance_prepare_imports_no_backend_and_uses_no_network_or_credentials(setup):
    script = '''
import importlib.abc
import os
import socket
import sys

class OfflineImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname in {"openai", "dotenv", "litellm", "agent.api_backend", "evaluation.regression"}:
            raise AssertionError("Offline preparation imported a model backend")
sys.meta_path.insert(0, OfflineImports())
getitem = os._Environ.__getitem__
def guarded_getitem(environ, key):
    if key == "DEEPSEEK_API_KEY":
        raise AssertionError("Offline preparation read a credential")
    return getitem(environ, key)
os._Environ.__getitem__ = guarded_getitem
def offline(*args, **kwargs):
    raise AssertionError("Offline preparation attempted network access")
socket.socket.connect = offline
socket.create_connection = offline
from evaluation.api_smoke import main
raise SystemExit(main(sys.argv[1:]))
'''
    output = setup.root / "real-provenance"
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script, "--config", str(setup.config),
         "--budget-ledger", str(setup.ledger), "--output-dir", str(output)],
        cwd=api_smoke.ROOT, capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    plan = read(output / "plan.json")
    source = api_smoke.ROOT / "evaluation/api_smoke.py"
    assert plan["binding"]["sources_sha256"][str(source)] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert any(path.replace("\\", "/").endswith("tau2/agent/llm_agent.py")
               for path in plan["binding"]["sources_sha256"])
    assert plan["budget"]["remaining_calls"] == 1
