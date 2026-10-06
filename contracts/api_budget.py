"""Cumulative API-budget validation; standard library only, no credential access."""
import hashlib
import json
import math
from pathlib import Path


def _number(value, name, *, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
            or (integer and not isinstance(value, int))):
        raise ValueError(f"Invalid nonnegative budget field: {name}")
    return value


def _budget(config, ledger):
    max_calls = _number(config["max_calls"], "max_calls", integer=True)
    limit = _number(config["budget_usd"], "budget_usd")
    for field in ("conservative_input_usd_per_million", "conservative_output_usd_per_million"):
        if _number(config[field], field) == 0:
            raise ValueError("Conservative price estimates must be positive")
    data = Path(ledger).read_bytes() if ledger else None
    previous = json.loads(data.decode("utf-8-sig")) if data is not None else {
        "calls": 0, "conservative_cost_usd": 0.0, "billing_unknown": False}
    if (previous.get("schema_version") == "resumable-api-summary-v1" or
            previous.get("scope") == "RESUMABLE_EXTENSION_DEVELOPMENT_BATCH") and "durable_ledger" not in previous:
        raise ValueError("A resumable budget summary requires its durable ledger reference")
    durable_origin = {}
    if "durable_ledger" in previous:
        from contracts.request_ledger import RequestLedger
        from contracts.provenance import digest
        reference = previous["durable_ledger"]
        if not isinstance(reference, dict) or set(reference) != {"path", "binding_sha256"}:
            raise ValueError("Invalid durable ledger reference")
        authoritative = RequestLedger.read_snapshot(Path(reference["path"]))
        if authoritative["binding_sha256"] != reference["binding_sha256"]:
            raise ValueError("Durable ledger identity differs from its budget receipt")
        durable_origin = {"durable_ledger": reference, "durable_snapshot_sha256": digest(authoritative)}
        previous = authoritative  # A stale JSON view cannot hide in-flight/unknown requests.
    if previous.get("billing_unknown") is not False:
        raise ValueError("Previous billing must be explicitly known")
    calls = _number(previous["calls"], "calls", integer=True)
    cost = _number(previous["conservative_cost_usd"], "conservative_cost_usd")
    if calls > max_calls or cost > limit:
        raise ValueError("Previous usage exceeds the configured cumulative budget")
    return {"calls": calls, "conservative_cost_usd": cost, "billing_unknown": False,
            "remaining_calls": max_calls - calls, "remaining_budget_usd": limit - cost,
            "ledger": str(Path(ledger).resolve()) if ledger else None,
            "ledger_sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
            **durable_origin}


def mark_interrupted_billing(backend, initial_calls):
    """A receipt is settled only after its cost has been added to the counter."""
    receipt = getattr(backend, "last_receipt", None) or {}
    if backend.calls > initial_calls and "conservative_cost_usd" not in receipt:
        backend.unknown_billing = True
