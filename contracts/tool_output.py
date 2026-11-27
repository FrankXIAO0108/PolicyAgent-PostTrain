"""Strict tool-output parsing; no repair or business execution."""
import json
import math


def strict_json_loads(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def constant(_):
        raise ValueError("Non-finite JSON constant")

    def number(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError("Non-finite JSON number")
        return parsed

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant, parse_float=number)


def tool_payload(text):
    """Require one outer envelope; tags inside JSON strings are ordinary data."""
    text = text.strip()
    if not text.startswith("<tool_call>") or not text.endswith("</tool_call>"):
        raise ValueError("Incomplete tool markup")
    value = strict_json_loads(text[len("<tool_call>"):-len("</tool_call>")])
    if (not isinstance(value, dict) or set(value) != {"name", "arguments"}
            or not isinstance(value["name"], str) or not value["name"]
            or not isinstance(value["arguments"], dict)):
        raise ValueError("Wrong tool schema")
    return value


def unparsed_tool_markup(text):
    """Detect a tool attempt left in assistant text, not a quoted explanation."""
    if not isinstance(text, str):
        return False
    text = text.strip()
    while text.startswith("<think>") and "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    return text.startswith(("<tool_call", "</tool_call"))
