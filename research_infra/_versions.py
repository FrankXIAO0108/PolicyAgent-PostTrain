"""Immutable JSON snapshots for research dataset and prompt versions."""

import json
import re
from pathlib import Path

from contracts.json_io import canonical
from contracts.provenance import digest
from contracts.request_ledger import _safe
from ._artifact_io import write_new


def safe_research_value(value):
    """Reject credentials and explicit private-reasoning fields/markup."""
    _safe(value)

    def check(item):
        if isinstance(item, dict):
            for key, child in item.items():
                _safe(key)
                if re.sub(r"[^a-z0-9]", "", key.lower()) in {
                    "agentthought",
                    "chainofthought",
                    "reasoningcontent",
                    "reasoning",
                    "thought",
                    "hiddenreasoning",
                    "analysiscontent",
                    "internalreasoning",
                }:
                    raise ValueError("Private reasoning field cannot be stored")
                check(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check(child)
        elif isinstance(item, str) and re.search(
            r"<\s*/?\s*(?:think|thinking|analysis)\s*>", item, re.I
        ):
            raise ValueError("Private reasoning markup cannot be stored")

    check(value)


class Versions:
    def __init__(self, root, namespace):
        self.directory = Path(root) / namespace if root is not None else None
        self.memory = {}

    def _path(self, key):
        return self.directory / (digest(key) + ".json")

    def put(self, key, value):
        safe_research_value({key: value})
        encoded = canonical({"key": key, "value": value, "value_sha256": digest(value)})
        if self.directory is None:
            if key in self.memory:
                raise FileExistsError(key)
            self.memory[key] = encoded
        else:
            self.directory.mkdir(parents=True, exist_ok=True)
            write_new(self._path(key), encoded.encode("utf-8"))

    def get(self, key):
        if self.directory is None:
            encoded = self.memory[key]
        else:
            encoded = self._path(key).read_text(encoding="utf-8")
        snapshot = json.loads(encoded)
        if (
            snapshot["key"] != key
            or set(snapshot) != {"key", "value", "value_sha256"}
            or snapshot["value_sha256"] != digest(snapshot["value"])
        ):
            raise ValueError("Snapshot binding mismatch")
        safe_research_value({key: snapshot["value"]})
        return snapshot["value"]
