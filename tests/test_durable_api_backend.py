"""Fake HTTP client plus the real SQLite request ledger; no provider calls or credentials."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from tau2.data_model.message import UserMessage

from agent.api_backend import DeepSeekProposer
from agent.local_backend import ModelProtocolError
from contracts.provenance import ROOT
from contracts.request_ledger import RequestLedger, LedgerBlocked, LedgerBudgetExceeded


INITIAL = {"calls": 2, "conservative_cost_usd": 0.125, "billing_unknown": False}
BINDING = {"scope": "FAKE_CLIENT_BACKEND_TEST"}


def response(usage=None, text="Please confirm."):
    usage = {"prompt_tokens": 100, "completion_tokens": 10} if usage is None else usage
    choice = NS(finish_reason="stop", message=NS(content=text, tool_calls=[]),
                model_dump=lambda: {"finish_reason": "stop", "message": {"content": text, "tool_calls": []}})
    return NS(model="fake-provider-model", id="fake-response", choices=[choice], usage=NS(model_dump=lambda: usage))


def rows(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute("SELECT * FROM requests ORDER BY rowid")]


@pytest.fixture
def setup(tmp_path):
    config = json.loads((ROOT / "configs/aftersales_deepseek_smoke_v1.json").read_text())
    path = tmp_path / "requests.sqlite3"
    with RequestLedger(path, BINDING, INITIAL, config["max_calls"], config["budget_usd"], create=True) as ledger:
        client = NS(chat=NS(completions=NS(create=Mock(return_value=response()))))
        backend = DeepSeekProposer(config, client=client, request_ledger=ledger)
        yield NS(config=config, ledger=ledger, path=path, client=client, backend=backend)


def invoke(backend):
    return backend(messages=[UserMessage.text("hello")], tools=[])


def test_pending_request_is_committed_before_http_and_settled_with_durable_id(setup):
    setup.backend.ledger_task_key = "controlled/extension:test/attempt-1"
    observed = []

    def send(**body):
        snapshot = RequestLedger.read_snapshot(setup.path)
        assert snapshot["pending_count"] == 1 and snapshot["calls"] == 3
        assert snapshot["billing_unknown"] and snapshot["reserved_cost_usd"] > 0
        assert snapshot["conservative_cost_usd"] == INITIAL["conservative_cost_usd"]
        row = rows(setup.path)[0]
        assert json.loads(row["request_json"]) == body and row["state"] == "PENDING"
        assert row["task_key"] == setup.backend.ledger_task_key
        observed.append(row["request_id"])
        return response()

    setup.client.chat.completions.create.side_effect = send
    assert invoke(setup.backend).content == "Please confirm."
    snapshot = setup.ledger.snapshot()
    assert snapshot["settled_count"] == 1 and not snapshot["billing_unknown"]
    assert snapshot["reserved_cost_usd"] == 0
    assert setup.backend.calls == 3 and setup.backend.estimated_cost == snapshot["conservative_cost_usd"]
    receipt = json.loads(rows(setup.path)[0]["receipt_json"])
    assert receipt["durable_request_id"] == observed[0] == setup.backend.last_receipt["durable_request_id"]
    assert receipt["call_number"] == 3
    assert "api_key" not in json.dumps(receipt)


def test_reopened_backend_uses_ledger_even_if_memory_counters_are_overwritten(setup):
    invoke(setup.backend)
    with RequestLedger(setup.path, BINDING, INITIAL, setup.config["max_calls"], setup.config["budget_usd"], create=False) as reopened:
        backend = DeepSeekProposer(setup.config, client=setup.client, request_ledger=reopened)
        assert backend.calls == 3
        backend.calls, backend.estimated_cost, backend.unknown_billing = 0, 0.0, False
        invoke(backend)
        assert backend.calls == reopened.snapshot()["calls"] == 4
        assert backend.estimated_cost > INITIAL["conservative_cost_usd"]


def test_begin_budget_rejection_sends_nothing_and_creates_no_failed_request(tmp_path):
    config = json.loads((ROOT / "configs/aftersales_deepseek_smoke_v1.json").read_text())
    initial = {"calls": 0, "conservative_cost_usd": 0.0, "billing_unknown": False}
    with RequestLedger(tmp_path / "requests.sqlite3", BINDING, initial, 5, 0.000001, create=True) as ledger:
        client = NS(chat=NS(completions=NS(create=Mock())))
        backend = DeepSeekProposer(config, client=client, request_ledger=ledger)
        ledger.fail = Mock(wraps=ledger.fail)
        with pytest.raises(LedgerBudgetExceeded):
            invoke(backend)
        client.chat.completions.create.assert_not_called()
        ledger.fail.assert_not_called()
        assert backend.last_receipt is None and not ledger.snapshot()["billing_unknown"]
        assert rows(ledger.path) == []


def test_api_failure_stores_only_error_class_and_blocks_future_requests(setup):
    setup.client.chat.completions.create.side_effect = RuntimeError("private-provider-detail")
    with pytest.raises(RuntimeError, match="no automatic retries"):
        invoke(setup.backend)
    row = rows(setup.path)[0]
    assert row["state"] == "UNKNOWN" and row["error_type"] == "RuntimeError"
    assert "private-provider-detail" not in str(row)
    assert setup.backend.unknown_billing and setup.backend.calls == 3
    with pytest.raises(RuntimeError, match="billing unknown"):
        invoke(setup.backend)
    assert setup.client.chat.completions.create.call_count == 1


@pytest.mark.parametrize("field,value", [("prompt_tokens", -1), ("prompt_tokens", True),
    ("prompt_tokens", float("nan")), ("prompt_tokens", float("inf")), ("completion_tokens", -1),
    ("completion_tokens", False), ("completion_tokens", 1.5), ("total_tokens", float("nan"))])
def test_invalid_billing_usage_is_unknown_and_cannot_resume(setup, field, value):
    usage = {"prompt_tokens": 100, "completion_tokens": 10}
    usage[field] = value
    setup.client.chat.completions.create.return_value = response(usage)
    with pytest.raises(ModelProtocolError):
        invoke(setup.backend)
    assert rows(setup.path)[0]["state"] == "UNKNOWN"
    assert setup.ledger.snapshot()["conservative_cost_usd"] == INITIAL["conservative_cost_usd"]
    assert setup.backend.unknown_billing


def test_missing_usage_calls_fail_without_a_settlement(setup):
    setup.client.chat.completions.create.return_value.usage = None
    with pytest.raises(ModelProtocolError):
        invoke(setup.backend)
    snapshot = setup.ledger.snapshot()
    assert snapshot["unknown_count"] == 1 and snapshot["settled_count"] == 0
    assert rows(setup.path)[0]["error_type"] == "ModelProtocolError"


@pytest.mark.parametrize("malformed", ["empty_choices", "no_choices", "truncated", "arguments", "choice_capture"])
def test_known_billing_is_settled_before_malformed_output_is_rejected(setup, malformed):
    result = response()
    if malformed == "empty_choices":
        result.choices = []
    elif malformed == "no_choices":
        result.choices = None
    elif malformed == "truncated":
        result.choices[0].finish_reason = "length"
    elif malformed == "arguments":
        result.choices[0].message.tool_calls = [NS(id="call1", function=NS(name="get_order_details", arguments="{"))]
    else:
        result.choices[0].model_dump = Mock(side_effect=ValueError("private-choice-detail"))
    setup.client.chat.completions.create.return_value = result
    setup.ledger.fail = Mock(wraps=setup.ledger.fail)
    with pytest.raises((ModelProtocolError, ValueError)):
        invoke(setup.backend)
    assert rows(setup.path)[0]["state"] == "SETTLED"
    assert not setup.backend.unknown_billing
    assert setup.backend.estimated_cost > INITIAL["conservative_cost_usd"]
    assert "private-choice-detail" not in str(rows(setup.path))
    setup.ledger.fail.assert_not_called()
    setup.client.chat.completions.create.return_value = response()
    invoke(setup.backend)
    assert setup.ledger.snapshot()["settled_count"] == 2


def test_keyboard_interrupt_keeps_pending_request_and_syncs_unknown(setup):
    setup.client.chat.completions.create.side_effect = KeyboardInterrupt
    setup.ledger.fail = Mock(wraps=setup.ledger.fail)
    with pytest.raises(KeyboardInterrupt):
        invoke(setup.backend)
    assert rows(setup.path)[0]["state"] == "PENDING"
    assert setup.backend.calls == 3 and setup.backend.unknown_billing
    setup.ledger.fail.assert_not_called()
    second = DeepSeekProposer(setup.config, client=setup.client, request_ledger=setup.ledger)
    with pytest.raises(RuntimeError, match="billing unknown"):
        invoke(second)
    assert setup.client.chat.completions.create.call_count == 1


def test_reservation_overrun_preserves_observed_cost_without_failing_twice(setup):
    setup.client.chat.completions.create.return_value = response({"prompt_tokens": 1000000, "completion_tokens": 10})
    setup.ledger.fail = Mock(wraps=setup.ledger.fail)
    with pytest.raises(LedgerBlocked):
        invoke(setup.backend)
    row = rows(setup.path)[0]
    assert row["state"] == "UNKNOWN" and row["reason"] == "RESERVATION_EXCEEDED"
    assert row["observed_cost_usd"] > row["reserve_usd"] and row["receipt_json"]
    assert setup.backend.unknown_billing
    assert setup.backend.estimated_cost == setup.ledger.snapshot()["conservative_cost_usd"]
    setup.ledger.fail.assert_not_called()


def test_interrupt_after_settlement_does_not_turn_known_bill_into_pending(setup):
    class InterruptedChoice:
        def model_dump(self):
            return {"finish_reason": "stop", "message": {"content": "Please confirm."}}

        @property
        def finish_reason(self):
            raise KeyboardInterrupt

    setup.client.chat.completions.create.return_value.choices = [InterruptedChoice()]
    with pytest.raises(KeyboardInterrupt):
        invoke(setup.backend)
    assert rows(setup.path)[0]["state"] == "SETTLED"
    assert not setup.backend.unknown_billing and setup.ledger.snapshot()["pending_count"] == 0


def test_hard_exit_during_fake_http_leaves_durable_pending_and_prevents_resend(setup, tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(setup.config), encoding="utf-8")
    script = '''
import ast, json, math, os, sys
from pathlib import Path
from types import SimpleNamespace as NS
from contracts.request_ledger import RequestLedger
source = Path('agent/api_backend.py').read_text(encoding='utf-8')
node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'DeepSeekProposer')
space = {'json':json, 'math':math, 'os':os, 'chat_messages':lambda messages:[], 'ModelProtocolError':ValueError}
exec(compile(ast.Module(body=[node], type_ignores=[]), '<actual-backend-class>', 'exec'), space)
config = json.loads(Path(sys.argv[2]).read_text())
ledger = RequestLedger(sys.argv[1], {'scope':'FAKE_CLIENT_BACKEND_TEST'},
    {'calls':2,'conservative_cost_usd':0.125,'billing_unknown':False}, config['max_calls'], config['budget_usd'], create=False)
def send(**body):
    assert RequestLedger.read_snapshot(sys.argv[1])['pending_count'] == 1
    os._exit(91)
client = NS(chat=NS(completions=NS(create=send)))
backend = space['DeepSeekProposer'](config, client=client, request_ledger=ledger)
backend(messages=[], tools=[])
'''
    completed = subprocess.run([sys.executable, "-X", "utf8", "-c", script, str(setup.path), str(config_path)],
                               cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert completed.returncode == 91, completed.stdout + completed.stderr
    assert RequestLedger.read_snapshot(setup.path)["pending_count"] == 1
    setup.backend.calls, setup.backend.estimated_cost, setup.backend.unknown_billing = 0, 0.0, False
    with pytest.raises(RuntimeError, match="billing unknown"):
        invoke(setup.backend)
    assert setup.backend.calls == 3 and setup.backend.unknown_billing
    setup.client.chat.completions.create.assert_not_called()
