"""Durable reservation and crash/concurrent writer regressions; no API access."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Barrier

import pytest

from contracts.request_ledger import LedgerBlocked, LedgerBudgetExceeded, LedgerIntegrityError, RequestLedger


BINDING = {"config": "cfg-hash", "protocol": "protocol-hash", "sources": {"runner": "code-hash"}}
INITIAL = {"calls": 124, "conservative_cost_usd": 0.2079147, "billing_unknown": False}
REQUEST = {"model": "fake-model", "messages": [{"role": "user", "content": "Check order #EXT001"}]}


def ledger(path, *, create=True, initial=INITIAL, binding=BINDING, max_calls=130, budget_usd=1.0):
    return RequestLedger(path, binding, initial, max_calls, budget_usd, create)


def test_pending_commit_is_readable_before_send_and_reservation_is_not_billed(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with ledger(path) as value:
        assert value._connection.execute("PRAGMA synchronous").fetchone()[0] == 2
        identifier = value.begin(REQUEST, 0.1, "controlled/extension:normal/attempt0")
        status = RequestLedger.read_snapshot(path)
        assert status["calls"] == 125 and status["pending_count"] == 1
        assert status["conservative_cost_usd"] == INITIAL["conservative_cost_usd"]
        assert status["reserved_cost_usd"] == pytest.approx(0.1)
        assert status["budget_exposure_usd"] == pytest.approx(0.3079147)
        assert status["remaining_budget_usd"] == pytest.approx(0.6920853)
        assert status["billing_unknown"]
        with pytest.raises(LedgerBlocked):
            value.begin(REQUEST, 0.1)
        value.settle(identifier, {"usage": {"input_tokens": 3, "output_tokens": 2}}, 0.01)
        status = value.snapshot()
        assert status["calls"] == 125 and status["settled_count"] == 1
        assert status["reserved_cost_usd"] == 0 and not status["billing_unknown"]
        assert status["conservative_cost_usd"] == pytest.approx(0.2179147)
    with ledger(path, create=False) as reopened:
        assert reopened.snapshot() == status
        row = reopened._connection.execute("SELECT * FROM requests").fetchone()
        assert json.loads(row["request_json"]) == REQUEST
        assert row["task_key"] == "controlled/extension:normal/attempt0"


def test_fail_keeps_reservation_and_cannot_be_cleared(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with ledger(path) as value:
        identifier = value.begin(REQUEST, 0.2)
        value.fail(identifier, "TimeoutError")
        status = value.snapshot()
        assert status["pending_count"] == 0 and status["unknown_count"] == 1
        assert status["reserved_cost_usd"] == 0.2 and status["billing_unknown"]
        assert status["conservative_cost_usd"] == INITIAL["conservative_cost_usd"]
        with pytest.raises(LedgerBlocked):
            value.settle(identifier, {"usage": {}}, 0.0)
    with ledger(path, create=False) as reopened:
        with pytest.raises(LedgerBlocked):
            reopened.begin(REQUEST, 0.0)


def test_overspend_preserves_observed_estimate_without_double_counting_reserve(tmp_path):
    with ledger(tmp_path / "ledger.sqlite3") as value:
        identifier = value.begin(REQUEST, 0.01)
        with pytest.raises(LedgerBlocked, match="RESERVATION_EXCEEDED"):
            value.settle(identifier, {"usage": {"total_tokens": 9}}, 0.02)
        status = value.snapshot()
        assert status["conservative_cost_usd"] == pytest.approx(0.2279147)
        assert status["reserved_cost_usd"] == 0.01
        assert status["budget_exposure_usd"] == pytest.approx(0.2279147)
        assert status["unknown_count"] == 1 and status["billing_unknown"]
        row = value._connection.execute("SELECT * FROM requests").fetchone()
        assert row["observed_cost_usd"] == 0.02 and row["reserve_usd"] == 0.01
        assert row["reason"] == "RESERVATION_EXCEEDED"


@pytest.mark.parametrize("cost", [-1, float("nan"), float("inf"), True, "0.1"])
def test_invalid_costs_cannot_release_pending_reservation(tmp_path, cost):
    with ledger(tmp_path / "ledger.sqlite3") as value:
        with pytest.raises(ValueError):
            value.begin(REQUEST, cost)
        assert value.snapshot()["calls"] == 124
        identifier = value.begin(REQUEST, 0.1)
        with pytest.raises(ValueError):
            value.settle(identifier, {}, cost)
        assert value.snapshot()["pending_count"] == 1


def test_finite_costs_cannot_overflow_snapshot_to_infinity(tmp_path):
    initial = {"calls": 0, "conservative_cost_usd": 1e308, "billing_unknown": False}
    with ledger(tmp_path / "ledger.sqlite3", initial=initial, budget_usd=1e308) as value:
        identifier = value.begin(REQUEST, 0.0)
        with pytest.raises(ValueError, match="aggregate observed_cost"):
            value.settle(identifier, {}, 1e308)
        status = value.snapshot()
        assert status["conservative_cost_usd"] == 1e308 and status["pending_count"] == 1
        assert status["billing_unknown"]


def test_budget_failure_does_not_record_or_send_request(tmp_path):
    with ledger(tmp_path / "ledger.sqlite3", max_calls=125) as value:
        with pytest.raises(LedgerBudgetExceeded):
            value.begin(REQUEST, 1.0)
        assert value.snapshot()["calls"] == 124
        identifier = value.begin(REQUEST, 0.01)
        value.settle(identifier, {}, 0.0)
        with pytest.raises(LedgerBudgetExceeded):
            value.begin(REQUEST, 0.0)
        assert value.snapshot()["calls"] == 125


@pytest.mark.parametrize("changes", [
    {"binding": {"config": "different"}},
    {"initial": {**INITIAL, "calls": 123}},
    {"max_calls": 131}, {"budget_usd": 2.0},
])
def test_resume_rejects_binding_initial_or_limit_drift(tmp_path, changes):
    path = tmp_path / "ledger.sqlite3"
    with ledger(path):
        pass
    with pytest.raises(LedgerIntegrityError):
        ledger(path, create=False, **changes)


def test_metadata_or_request_tampering_is_detected_by_readonly_status(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with ledger(path) as value:
        value.begin(REQUEST, 0.1)
    with sqlite3.connect(path) as connection:
        original = connection.execute("SELECT manifest_json FROM metadata").fetchone()[0]
        connection.execute("UPDATE metadata SET manifest_json=?", (original.replace("cfg-hash", "tampered"),))
    with pytest.raises(LedgerIntegrityError, match="metadata hash"):
        RequestLedger.read_snapshot(path)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE metadata SET manifest_json=?", (original,))
        connection.execute("UPDATE requests SET request_json='{}'")
    with pytest.raises(LedgerIntegrityError, match="request hash"):
        RequestLedger.read_snapshot(path)


@pytest.mark.parametrize("statement", ["UPDATE requests SET observed_cost_usd=0.0", "DELETE FROM requests"])
def test_edited_cost_or_removed_attempt_cannot_free_budget(tmp_path, statement):
    path = tmp_path / "ledger.sqlite3"
    with ledger(path) as value:
        identifier = value.begin(REQUEST, 0.1)
        value.settle(identifier, {}, 0.01)
    with sqlite3.connect(path) as connection:
        connection.execute(statement)
    with pytest.raises(LedgerIntegrityError, match="state hash"):
        RequestLedger.read_snapshot(path)


@pytest.mark.parametrize("initial", [{**INITIAL, "billing_unknown": True},
                                     {"calls": 124, "conservative_cost_usd": 0.2079147}])
def test_legacy_unknown_or_missing_flag_summary_is_preserved_but_blocks(tmp_path, initial):
    with ledger(tmp_path / "ledger.sqlite3", initial=initial) as value:
        assert value.snapshot()["billing_unknown"]
        with pytest.raises(LedgerBlocked):
            value.begin(REQUEST, 0.01)


def test_existing_file_never_replaced_missing_readonly_never_created(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        RequestLedger.read_snapshot(path)
    assert not path.exists()
    with pytest.raises(sqlite3.OperationalError):
        ledger(path, create=False)
    assert not path.exists()
    with ledger(path):
        pass
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        ledger(path)
    assert path.read_bytes() == before
    RequestLedger.read_snapshot(path)
    assert path.read_bytes() == before


def test_writer_race_allows_only_one_durable_pending_request(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with ledger(path):
        pass
    barrier = Barrier(2)
    def attempt():
        with ledger(path, create=False) as value:
            barrier.wait(timeout=10)
            try:
                return ("begun", value.begin(REQUEST, 0.1))
            except LedgerBlocked:
                return ("blocked", None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attempt(), range(2)))
    assert sorted(row[0] for row in results) == ["begun", "blocked"]
    assert RequestLedger.read_snapshot(path)["calls"] == 125


def test_real_process_exit_after_begin_remains_blocked_on_reopen(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    code = f'''
import os
from contracts.request_ledger import RequestLedger
ledger=RequestLedger({str(path)!r},{BINDING!r},{INITIAL!r},130,1.0,True)
ledger.begin({REQUEST!r},0.1,task_key="crash/attempt0")
os._exit(23)
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                            env=os.environ.copy(), capture_output=True, text=True, timeout=30)
    assert result.returncode == 23, result.stderr
    with ledger(path, create=False) as value:
        status = value.snapshot()
        assert status["calls"] == 125 and status["pending_count"] == 1
        assert status["reserved_cost_usd"] == 0.1 and status["billing_unknown"]
        with pytest.raises(LedgerBlocked):
            value.begin(REQUEST, 0.1)


@pytest.mark.parametrize("unsafe", [{"api_key": "value"}, {"headers": {"Authorization": "value"}},
                                    {"messages": [{"content": "sk-unit_test_secret_12345"}]}])
def test_credentials_never_enter_request_or_receipt_storage(tmp_path, unsafe):
    path = tmp_path / "ledger.sqlite3"
    with ledger(path) as value:
        with pytest.raises(ValueError, match="Credential"):
            value.begin(unsafe, 0.1)
        assert value.snapshot()["calls"] == 124
        identifier = value.begin(REQUEST, 0.1)
        with pytest.raises(ValueError, match="Credential"):
            value.settle(identifier, unsafe, 0.01)
        with pytest.raises(ValueError, match="exception class name"):
            value.fail(identifier, "TimeoutError: private connection information")
        assert value.snapshot()["pending_count"] == 1
    data = path.read_bytes()
    assert b"sk-unit_test_secret" not in data and b"private connection information" not in data


def test_settlement_is_once_only_and_close_is_idempotent(tmp_path):
    value = ledger(tmp_path / "ledger.sqlite3")
    identifier = value.begin(REQUEST, 0.1)
    value.settle(identifier, {}, 0.01)
    with pytest.raises(LedgerBlocked):
        value.settle(identifier, {}, 0.01)
    with pytest.raises(LedgerBlocked):
        value.fail(identifier, "ParseError")
    value.close()
    value.close()
    with pytest.raises(RuntimeError, match="closed"):
        value.snapshot()
