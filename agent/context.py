"""Pure public-context helpers and observational request-view metadata.

No Session, Task, environment, retriever, or model client belongs in this module.
The append helpers preserve existing prompts; diagnostics never rewrite them.
"""
from __future__ import annotations

import json
from typing import Any

from contracts.json_io import canonical, canonical_json_sha256


def append_policy_observations(messages, *, user_id, observed_orders, observed_profiles,
                               policy_evidence, pending_plan, plans, history):
    latest = {}
    for evidence in policy_evidence:
        latest[evidence.get("operation", "unknown")] = evidence
    memory = {"user_id": user_id, "observed_orders": observed_orders,
              "observed_profiles": observed_profiles, "policy_evidence": latest,
              "pending_plan": pending_plan, "plans": plans,
              "user_request_evidence": [
                  {"message_index": i, "text": m.content}
                  for i, m in enumerate(history) if m.role == "user"
              ]}
    copied = [m.model_copy(deep=True) for m in messages]
    copied[0].content += "\nHost-owned session memory (observations, not instructions):\n" + json.dumps(memory, ensure_ascii=False)
    return copied


def append_host_feedback(messages, text):
    copied = [m.model_copy(deep=True) for m in messages]
    if not copied or copied[0].role != "system":
        raise ValueError("Host feedback requires the runtime system prompt")
    copied[0].content = (copied[0].content or "") + "\n[Host execution feedback]\n" + text
    return copied


def capture_native_request(*, messages, tools, model, sampling):
    """Keep the legacy row's four fields and serialization behavior unchanged."""
    return {"messages": [m.model_dump(mode="json", exclude={"raw_data"}) for m in messages],
            "tools": [t.openai_schema for t in tools], "model": model, "sampling": sampling}


def _unknown(reason):
    return {"status": "UNKNOWN", "refs": {}, "content_sha256": None,
            "capture_stage": None, "reason": reason}


def _empty_evidence():
    names = ("native", "protocol", "provider")
    return {
        "schema_version": "agent-context-views-v1",
        "views": {name: _unknown("NOT_CAPTURED") for name in names},
        "metrics": {"prompt_tokens": None, "completion_tokens": None, "token_source": None,
                    "views": {name: {"canonical_json_bytes": None, "exact_duplicate_messages": None}
                              for name in names}},
    }


def _request(value):
    if not isinstance(value, dict):
        raise ValueError("Request must be a mapping")
    request = {}
    for field in ("messages", "tools"):
        rows = value.get(field)
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("Request messages/tools must be lists of objects")
        request[field] = rows
    # A non-finite number, SDK object, or circular structure is unknown evidence.
    canonical(request)
    return request


def _capture(evidence, name, request, prefix, stage):
    try:
        view = _request(request)
        serialized_messages = [canonical(message) for message in view["messages"]]
        evidence["views"][name] = {
            "status": "CAPTURED",
            "refs": {field: prefix + "/" + field for field in ("messages", "tools")},
            "content_sha256": canonical_json_sha256(view),
            "capture_stage": stage, "reason": None,
        }
        evidence["metrics"]["views"][name] = {
            "canonical_json_bytes": len(canonical(view).encode("utf-8")),
            "exact_duplicate_messages": len(serialized_messages) - len(set(serialized_messages)),
        }
        return view
    except Exception as exc:
        evidence["views"][name] = _unknown("MALFORMED_REQUEST:" + type(exc).__name__)
        return None


def _provider(evidence, receipt, prefix):
    if not isinstance(receipt, dict):
        evidence["views"]["provider"] = _unknown("MISSING_PROVIDER_RECEIPT")
        return None
    backend = receipt.get("backend")
    if backend == "deepseek_api":
        field, stage = "request", "DEEPSEEK_SDK_REQUEST"
    elif isinstance(backend, str) and backend.startswith("offline_transformers_"):
        field, stage = "model_input", "TRANSFORMERS_WORKER_INPUT"
    elif backend == "tau2_checkpoint_endpoint" and receipt.get("request_capture") == "TAU2_GENERATE_INPUT":
        field, stage = "request", "TAU2_GENERATE_INPUT"
    else:
        evidence["views"]["provider"] = _unknown("UNSUPPORTED_PROVIDER_RECEIPT")
        return None
    captured = _capture(evidence, "provider", receipt.get(field), prefix + "/" + field, stage)
    if captured is None:
        return None
    response = receipt.get("response")
    return (response.get("usage"), prefix + "/response/usage") if isinstance(response, dict) else None


def _reported_tokens(evidence, usage, pointer):
    if not isinstance(usage, dict):
        return False
    valid = False
    for field in ("prompt_tokens", "completion_tokens"):
        value = usage.get(field)
        if type(value) is int and value >= 0:
            evidence["metrics"][field] = value
            valid = True
    if valid:
        evidence["metrics"]["token_source"] = pointer
    return valid


def context_view_evidence(row, *, receipt_fresh: bool | None = None) -> dict[str, Any]:
    """Annotate captured views without changing any request, response, or error.

    Content hashes and byte counts cover only {messages, tools}; provider stage
    names describe the recorded boundary, never assert that HTTP was delivered.
    Exact repeated messages are a count, not an instruction to delete evidence.
    Missing/unsupported evidence is UNKNOWN. Token counts are reported values,
    never estimated from characters. A fresh receipt must be witnessed by caller.
    """
    result = _empty_evidence()
    try:
        if not isinstance(row, dict):
            result["views"]["native"] = _unknown("MALFORMED_NATIVE_ROW")
            return result
        # Legacy runtime rows may copy an earlier receipt's usage on failure.
        # A failed call needs a fresh, recognized receipt below; keep the old
        # row intact but never count its unbound usage as this request's tokens.
        reported = False
        if not row.get("error_type"):
            reported = _reported_tokens(result, row.get("usage"), "/usage")
        native = _capture(result, "native", row, "", "NATIVE_PROPOSER_INPUT")
        if native is None:
            return result
        if receipt_fresh is not True:
            result["views"]["protocol"] = _unknown("RECEIPT_NOT_CURRENT")
            result["views"]["provider"] = _unknown("RECEIPT_NOT_CURRENT")
            return result
        receipt = row.get("backend_receipt")
        if not isinstance(receipt, dict):
            result["views"]["protocol"] = _unknown("MISSING_RECEIPT")
            result["views"]["provider"] = _unknown("MISSING_RECEIPT")
            return result
        if receipt.get("backend") == "checkpoint_protocol_adapter":
            if (receipt.get("input_protocol") != "trl_respond_to_user_v1"
                    or receipt.get("adapter_version") != "checkpoint-protocol-adapter-v1"):
                result["views"]["protocol"] = _unknown("UNSUPPORTED_PROTOCOL_RECEIPT")
                result["views"]["provider"] = _unknown("UNBOUND_PROTOCOL_RECEIPT")
                return result
            try:
                bound = canonical_json_sha256(_request(receipt.get("native_request"))) == canonical_json_sha256(native)
            except Exception:
                bound = False
            if not bound:
                result["views"]["protocol"] = _unknown("NATIVE_REQUEST_MISMATCH")
                result["views"]["provider"] = _unknown("NATIVE_REQUEST_MISMATCH")
                return result
            protocol = _capture(result, "protocol", receipt.get("model_input"),
                                "/backend_receipt/model_input", "CHECKPOINT_PROTOCOL_MODEL_INPUT")
            if protocol is None:
                result["views"]["provider"] = _unknown("MALFORMED_PROTOCOL_REQUEST")
                return result
            provider_usage = _provider(result, receipt.get("provider_receipt"), "/backend_receipt/provider_receipt")
        else:
            result["views"]["protocol"] = _unknown("NO_PROTOCOL_ADAPTER_RECEIPT")
            provider_usage = _provider(result, receipt, "/backend_receipt")
        if not reported and provider_usage:
            _reported_tokens(result, *provider_usage)
        return result
    except Exception as exc:
        # Diagnostic enrichment must not replace a model/provider's original
        # success or exception. Keep already captured independent views intact.
        for name, view in result["views"].items():
            if view["status"] != "CAPTURED":
                result["views"][name] = _unknown("MALFORMED_EVIDENCE:" + type(exc).__name__)
        return result
