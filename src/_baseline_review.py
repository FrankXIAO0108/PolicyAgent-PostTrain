"""Shared readers for the frozen-baseline dossier and review scripts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def get_first_simulation(result: dict[str, Any]) -> dict[str, Any]:
    simulations = result.get("simulations") or []
    if not simulations:
        raise ValueError("No simulations found.")
    simulation = simulations[0]
    if not isinstance(simulation, dict):
        raise TypeError("Simulation is not a dict.")
    return simulation


def extract_primary_content(raw: dict[str, Any]) -> Any:
    for key in ("content", "text", "message"):
        value = raw.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def extract_tool_calls(raw: dict[str, Any]) -> list[Any]:
    calls: list[Any] = []
    for key in ("tool_calls", "tool_call", "function_call"):
        value = raw.get(key)
        if not value:
            continue
        if isinstance(value, list):
            calls.extend(value)
        else:
            calls.append(value)
    return calls


def extract_tool_result(raw: dict[str, Any]) -> Any:
    for key in ("tool_result", "result", "observation"):
        value = raw.get(key)
        if value not in (None, "", [], {}):
            return value
    return None
