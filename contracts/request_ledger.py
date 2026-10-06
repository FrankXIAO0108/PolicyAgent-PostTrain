"""Durable request reservations, separate from estimated observed API costs.

The caller must begin before sending, settle before parsing, and never resend a
PENDING/UNKNOWN request. There is deliberately no unlock or reconciliation API.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from uuid import uuid4


SCHEMA = "aftersales-request-ledger-v1"
SECRET_KEYS = {"apikey", "xapikey", "authorization", "proxyauthorization", "password",
               "clientsecret", "secretkey", "accesstoken", "refreshtoken", "credentials"}
SECRET_VALUE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}|\bbearer\s+\S+", re.I)


class LedgerIntegrityError(ValueError):
    """Stored data or the caller's binding is inconsistent."""


class LedgerBlocked(RuntimeError):
    """An unresolved request prevents another API request."""


class LedgerBudgetExceeded(RuntimeError):
    """The next reservation does not fit the immutable budget."""


def _number(value, name, *, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
            or (integer and not isinstance(value, int))):
        raise ValueError("Invalid finite nonnegative field: " + name)
    return value


def _safe(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Ledger JSON keys must be strings")
            if re.sub(r"[^a-z0-9]", "", key.lower()) in SECRET_KEYS:
                raise ValueError("Credential fields must not enter the request ledger")
            _safe(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _safe(item)
    elif isinstance(value, str) and SECRET_VALUE.search(value):
        raise ValueError("Credential-like values must not enter the request ledger")


def _json(value):
    _safe(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _load(value):
    parsed = json.loads(value)
    if _json(parsed) != value:
        raise LedgerIntegrityError("Noncanonical or unsafe stored JSON")
    return parsed


def _manifest(binding, initial_budget, max_calls, budget_usd):
    if not isinstance(binding, dict) or not isinstance(initial_budget, dict):
        raise ValueError("binding and initial_budget must be objects")
    _number(max_calls, "max_calls", integer=True)
    _number(budget_usd, "budget_usd")
    calls = _number(initial_budget["calls"], "initial calls", integer=True)
    cost = _number(initial_budget["conservative_cost_usd"], "initial conservative_cost_usd")
    # Old summaries without this flag are never silently interpreted as known.
    if "billing_unknown" in initial_budget and not isinstance(initial_budget["billing_unknown"], bool):
        raise ValueError("initial billing_unknown must be a boolean")
    reserved = _number(initial_budget.get("reserved_cost_usd", 0), "initial reserved_cost_usd")
    exposure = _number(initial_budget.get("budget_exposure_usd", cost + reserved), "initial budget_exposure_usd")
    if exposure < max(cost, reserved) or calls > max_calls or exposure > budget_usd:
        raise ValueError("Initial usage is inconsistent with the immutable budget")
    if reserved and initial_budget.get("billing_unknown") is False:
        raise ValueError("Initial reservations cannot have explicitly known billing")
    return {"schema_version": SCHEMA, "binding": binding, "initial_budget": initial_budget,
            "max_calls": max_calls, "budget_usd": budget_usd}


class RequestLedger:
    def __init__(self, path, binding: dict, initial_budget: dict,
                 max_calls: int, budget_usd: float, create: bool):
        self.path = Path(path).resolve()
        self._expected = _json(_manifest(binding, initial_budget, max_calls, budget_usd))
        self._connection = None
        if type(create) is not bool:
            raise ValueError("create must be a boolean")
        if create:
            # O_EXCL prevents an existing or racing ledger from being overwritten.
            with self.path.open("xb"):
                pass
        try:
            self._connection = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True,
                                               isolation_level=None, timeout=5)
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA journal_mode=DELETE")
            self._connection.execute("PRAGMA busy_timeout=5000")
            if create:
                with self._transaction(write=True):
                    self._connection.execute("""CREATE TABLE metadata (
                        singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                        manifest_json TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
                        requests_sha256 TEXT NOT NULL)""")
                    self._connection.execute("""CREATE TABLE requests (
                        request_id TEXT PRIMARY KEY, task_key TEXT,
                        request_json TEXT NOT NULL, request_sha256 TEXT NOT NULL,
                        state TEXT NOT NULL CHECK(state IN ('PENDING','SETTLED','UNKNOWN')),
                        reserve_usd REAL NOT NULL, observed_cost_usd REAL,
                        receipt_json TEXT, receipt_sha256 TEXT,
                        error_type TEXT, reason TEXT)""")
                    self._connection.execute("INSERT INTO metadata VALUES (1, ?, ?, ?)",
                                             (self._expected, _sha(self._expected), _sha("[]")))
            self._integrity_check()
            self.snapshot()
        except BaseException:
            self.close()
            raise

    def _connection_or_raise(self):
        if self._connection is None:
            raise RuntimeError("Request ledger is closed")
        return self._connection

    @contextmanager
    def _transaction(self, *, write=False):
        connection = self._connection_or_raise()
        connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

    def _integrity_check(self):
        rows = self._connection_or_raise().execute("PRAGMA quick_check").fetchall()
        if len(rows) != 1 or rows[0][0] != "ok":
            raise LedgerIntegrityError("SQLite integrity check failed")

    def _metadata(self):
        rows = self._connection_or_raise().execute("SELECT * FROM metadata").fetchall()
        if len(rows) != 1 or rows[0]["singleton"] != 1:
            raise LedgerIntegrityError("Missing or duplicate ledger metadata")
        row = rows[0]
        if _sha(row["manifest_json"]) != row["manifest_sha256"]:
            raise LedgerIntegrityError("Ledger metadata hash mismatch")
        if self._expected is not None and row["manifest_json"] != self._expected:
            raise LedgerIntegrityError("Ledger binding, initial budget, or limits changed")
        value = _load(row["manifest_json"])
        if value.get("schema_version") != SCHEMA:
            raise LedgerIntegrityError("Unsupported ledger schema")
        if _manifest(value["binding"], value["initial_budget"], value["max_calls"], value["budget_usd"]) != value:
            raise LedgerIntegrityError("Invalid metadata fields")
        return value

    def _rows(self):
        rows = self._connection_or_raise().execute("SELECT * FROM requests ORDER BY rowid").fetchall()
        for row in rows:
            if not re.fullmatch(r"[0-9a-f]{32}", row["request_id"]):
                raise LedgerIntegrityError("Malformed request ID")
            if _sha(row["request_json"]) != row["request_sha256"] or not isinstance(_load(row["request_json"]), dict):
                raise LedgerIntegrityError("Stored request hash or schema mismatch")
            _number(row["reserve_usd"], "stored reserve_usd")
            if row["observed_cost_usd"] is not None:
                _number(row["observed_cost_usd"], "stored observed_cost_usd")
            if row["receipt_json"] is not None:
                if (_sha(row["receipt_json"]) != row["receipt_sha256"]
                        or not isinstance(_load(row["receipt_json"]), dict)):
                    raise LedgerIntegrityError("Stored receipt hash or schema mismatch")
            elif row["receipt_sha256"] is not None:
                raise LedgerIntegrityError("Receipt hash without a receipt")
            if row["state"] == "PENDING":
                if any(row[key] is not None for key in ("observed_cost_usd", "receipt_json", "error_type", "reason")):
                    raise LedgerIntegrityError("Pending request has settlement evidence")
            elif row["state"] == "SETTLED":
                if (row["observed_cost_usd"] is None or row["receipt_json"] is None
                        or row["observed_cost_usd"] > row["reserve_usd"]
                        or row["reason"] is not None or row["error_type"] is not None):
                    raise LedgerIntegrityError("Invalid settled request")
            elif row["state"] == "UNKNOWN":
                if row["reason"] not in {"REQUEST_FAILED", "RESERVATION_EXCEEDED", "BUDGET_EXCEEDED"}:
                    raise LedgerIntegrityError("Unknown request lacks its blocking reason")
            else:
                raise LedgerIntegrityError("Unknown request state")
            if row["error_type"] is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,127}", row["error_type"]):
                raise LedgerIntegrityError("Stored error must contain a type only")
            if row["task_key"] is not None:
                _safe(row["task_key"])
        actual = _sha(_json([dict(row) for row in rows]))
        expected = self._connection.execute("SELECT requests_sha256 FROM metadata WHERE singleton=1").fetchone()[0]
        if actual != expected:
            raise LedgerIntegrityError("Request state hash mismatch")
        return rows

    def _seal_state(self):
        """Commit state and its integrity digest in the same SQLite transaction."""
        rows = self._connection.execute("SELECT * FROM requests ORDER BY rowid").fetchall()
        self._connection.execute("UPDATE metadata SET requests_sha256=? WHERE singleton=1",
                                 (_sha(_json([dict(row) for row in rows])),))

    def _snapshot(self):
        metadata, rows = self._metadata(), self._rows()
        initial = metadata["initial_budget"]
        observed = initial["conservative_cost_usd"] + sum(row["observed_cost_usd"] or 0 for row in rows)
        unresolved = [row for row in rows if row["state"] != "SETTLED"]
        reserved = initial.get("reserved_cost_usd", 0) + sum(row["reserve_usd"] for row in unresolved)
        exposure = initial.get("budget_exposure_usd", initial["conservative_cost_usd"] + initial.get("reserved_cost_usd", 0))
        exposure += sum(row["observed_cost_usd"] if row["state"] == "SETTLED"
                        else max(row["reserve_usd"], row["observed_cost_usd"] or 0) for row in rows)
        calls = initial["calls"] + len(rows)
        unknown = initial.get("billing_unknown") is not False or bool(unresolved)
        return {"calls": calls, "conservative_cost_usd": observed,
                "observed_cost_usd": observed, "reserved_cost_usd": reserved,
                "budget_exposure_usd": exposure, "billing_unknown": unknown,
                "pending_count": sum(row["state"] == "PENDING" for row in rows),
                "unknown_count": sum(row["state"] == "UNKNOWN" for row in rows),
                "settled_count": sum(row["state"] == "SETTLED" for row in rows),
                "remaining_calls": max(0, metadata["max_calls"] - calls),
                "remaining_budget_usd": max(0.0, metadata["budget_usd"] - exposure),
                "max_calls": metadata["max_calls"], "budget_usd": metadata["budget_usd"],
                "metadata_sha256": _sha(_json(metadata)),
                "binding_sha256": _sha(_json(metadata["binding"])),
                "initial_budget_sha256": _sha(_json(initial)),
                "blocking_reasons": sorted({row["reason"] or "PENDING_REQUEST" for row in unresolved}
                                           | ({"INITIAL_BILLING_UNKNOWN"} if initial.get("billing_unknown") is not False else set()))}

    def begin(self, request: dict, reserve_usd: float, task_key: str | None = None) -> str:
        if not isinstance(request, dict):
            raise ValueError("Request body must be an object")
        payload = _json(request)
        _number(reserve_usd, "reserve_usd")
        if task_key is not None and (not isinstance(task_key, str) or len(task_key) > 1024):
            raise ValueError("task_key must be a short string or null")
        _safe(task_key)
        identifier = uuid4().hex
        with self._transaction(write=True):
            snapshot = self._snapshot()
            if snapshot["billing_unknown"]:
                raise LedgerBlocked("An unresolved request or initial unknown billing blocks new requests")
            if snapshot["remaining_calls"] < 1 or reserve_usd > snapshot["remaining_budget_usd"]:
                raise LedgerBudgetExceeded("Request reservation exceeds the cumulative budget")
            self._connection.execute("""INSERT INTO requests
                (request_id,task_key,request_json,request_sha256,state,reserve_usd)
                VALUES (?,?,?,?, 'PENDING',?)""", (identifier, task_key, payload, _sha(payload), reserve_usd))
            self._seal_state()
        return identifier  # FULL synchronous commit completed before the caller can send.

    def settle(self, request_id: str, receipt: dict, cost_usd: float):
        _number(cost_usd, "cost_usd")
        if not isinstance(receipt, dict):
            raise ValueError("Receipt must be a sanitized object")
        payload = _json(receipt)
        blocked = None
        with self._transaction(write=True):
            snapshot = self._snapshot()
            row = self._pending(request_id)
            # Finite operands can still overflow float aggregates. Keep the
            # already-durable pending reservation rather than emit Infinity.
            _number(snapshot["conservative_cost_usd"] + cost_usd, "aggregate observed_cost_usd")
            _number(snapshot["budget_exposure_usd"] - row["reserve_usd"]
                    + max(row["reserve_usd"], cost_usd), "aggregate budget_exposure_usd")
            if cost_usd > row["reserve_usd"]:
                blocked = "RESERVATION_EXCEEDED"
            elif snapshot["budget_exposure_usd"] - row["reserve_usd"] + cost_usd > snapshot["budget_usd"]:
                blocked = "BUDGET_EXCEEDED"
            self._connection.execute("""UPDATE requests SET state=?, observed_cost_usd=?,
                receipt_json=?,receipt_sha256=?,reason=? WHERE request_id=?""",
                ("UNKNOWN" if blocked else "SETTLED", cost_usd, payload, _sha(payload), blocked, request_id))
            self._seal_state()
        if blocked:
            raise LedgerBlocked(blocked + ": observed estimate preserved; no automatic continuation")

    def _pending(self, request_id):
        row = self._connection_or_raise().execute("SELECT * FROM requests WHERE request_id=?", (request_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown ledger request ID")
        if row["state"] != "PENDING":
            raise LedgerBlocked("Only a pending request may be settled or failed once")
        return row

    def fail(self, request_id: str, error_type: str):
        if not isinstance(error_type, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,127}", error_type):
            raise ValueError("error_type must be an exception class name, never exception text")
        with self._transaction(write=True):
            self._snapshot()
            self._pending(request_id)
            self._connection.execute("UPDATE requests SET state='UNKNOWN',error_type=?,reason='REQUEST_FAILED' WHERE request_id=?",
                                     (error_type, request_id))
            self._seal_state()

    def snapshot(self) -> dict:
        with self._transaction():
            return self._snapshot()

    @classmethod
    def read_snapshot(cls, path) -> dict:
        """Read an existing ledger with mode=ro; never creates or changes a file."""
        reader = cls.__new__(cls)
        reader.path, reader._expected = Path(path).resolve(), None
        reader._connection = sqlite3.connect(reader.path.as_uri() + "?mode=ro", uri=True,
                                             isolation_level=None, timeout=5)
        reader._connection.row_factory = sqlite3.Row
        try:
            reader._connection.execute("PRAGMA query_only=ON")
            reader._integrity_check()
            return reader.snapshot()
        finally:
            reader.close()

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self):
        self._connection_or_raise()
        return self

    def __exit__(self, *args):
        self.close()
