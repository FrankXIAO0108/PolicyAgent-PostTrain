"""Canonical JSON serialization shared by execution, evaluation and training."""
import hashlib
import json
from typing import Any

def canonical_json_sha256(value: Any) -> str:
    """Stabilize JSON serialization without dropping IDs, errors or messages."""
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()



def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
