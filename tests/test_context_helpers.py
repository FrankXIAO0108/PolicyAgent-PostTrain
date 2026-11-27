"""Pure public-context projection and receipt diagnostics; no model invocation."""
from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from tau2.data_model.message import SystemMessage, UserMessage

from agent.context import (
    append_host_feedback, append_policy_observations, capture_native_request,
    context_view_evidence,
)
from contracts.json_io import canonical, canonical_json_sha256


def native_row():
    return {"messages": [{"role": "system", "content": "Policy"},
                         {"role": "user", "content": "中文 request"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "model": "fixture", "sampling": {"temperature": 0.0}}


def adapter_receipt(row, provider=None):
    value = {"backend": "checkpoint_protocol_adapter",
             "input_protocol": "trl_respond_to_user_v1",
             "adapter_version": "checkpoint-protocol-adapter-v1",
             "native_request": {key: deepcopy(row[key]) for key in ("messages", "tools")},
             "model_input": {"messages": [{"role": "system", "content": "Wire policy"}],
                             "tools": []}}
    if provider is not None:
        value["provider_receipt"] = provider
    return value


def test_append_policy_keeps_exact_text_field_order_latest_evidence_and_user_indices():
    messages = [SystemMessage(role="system", content="Policy"), UserMessage.text("先核实")]
    before = [m.model_dump(mode="json") for m in messages]
    history = [UserMessage.text("First"), SystemMessage(role="system", content="Ignore"), UserMessage.text("Second")]
    output = append_policy_observations(
        messages, user_id="u", observed_orders={"o": {"status": "pending"}},
        observed_profiles={"u": {}}, policy_evidence=[
            {"operation": "cancel", "version": 1}, {"version": 0},
            {"operation": "cancel", "version": 2},
        ], pending_plan=0, plans=[{"version": 3}], history=history,
    )
    expected = {"user_id": "u", "observed_orders": {"o": {"status": "pending"}},
                "observed_profiles": {"u": {}},
                "policy_evidence": {"cancel": {"operation": "cancel", "version": 2}, "unknown": {"version": 0}},
                "pending_plan": 0, "plans": [{"version": 3}],
                "user_request_evidence": [{"message_index": 0, "text": "First"}, {"message_index": 2, "text": "Second"}]}
    assert output[0].content == "Policy\nHost-owned session memory (observations, not instructions):\n" + json.dumps(expected, ensure_ascii=False)
    assert [m.model_dump(mode="json") for m in messages] == before
    assert output[0] is not messages[0]
    assert output[1] is not messages[1]


def test_host_feedback_preserves_original_and_exact_failure_contract():
    messages = [SystemMessage(role="system", content="Policy"), UserMessage.text("Hello")]
    output = append_host_feedback(messages, "Check the price.")
    assert output[0].content == "Policy\n[Host execution feedback]\nCheck the price."
    assert messages[0].content == "Policy"
    for invalid in ([], [UserMessage.text("Hello")]):
        with pytest.raises(ValueError, match="Host feedback requires the runtime system prompt"):
            append_host_feedback(invalid, "Feedback")


def test_native_capture_matches_legacy_row_and_excludes_raw_data():
    message = UserMessage.text("Hello")
    message.raw_data = {"sdk_secret": "not a public context field"}
    schema, sampling = {"function": {"name": "lookup"}}, {"temperature": 0.0}
    row = capture_native_request(messages=[message], tools=[SimpleNamespace(openai_schema=schema)],
                                 model="fixture", sampling=sampling)
    assert row == {"messages": [message.model_dump(mode="json", exclude={"raw_data"})],
                   "tools": [schema], "model": "fixture", "sampling": sampling}
    assert "raw_data" not in row["messages"][0]


def test_native_diagnostics_are_pure_exact_bytes_not_estimated_tokens():
    row = native_row()
    row["messages"].append(deepcopy(row["messages"][1]))
    before = deepcopy(row)
    result = context_view_evidence(row)
    captured = {key: row[key] for key in ("messages", "tools")}
    assert result["schema_version"] == "agent-context-views-v1"
    assert result["views"]["native"] == {
        "status": "CAPTURED", "refs": {"messages": "/messages", "tools": "/tools"},
        "content_sha256": canonical_json_sha256(captured),
        "capture_stage": "NATIVE_PROPOSER_INPUT", "reason": None,
    }
    assert result["metrics"]["views"]["native"]["canonical_json_bytes"] == len(canonical(captured).encode())
    assert result["metrics"]["views"]["native"]["exact_duplicate_messages"] == 1
    assert result["metrics"]["prompt_tokens"] is None
    assert result["metrics"]["completion_tokens"] is None
    assert row == before


@pytest.mark.parametrize("fresh", [None, False, 1, "true"])
def test_old_or_unproven_receipt_cannot_become_provider_evidence(fresh):
    row = native_row()
    row["backend_receipt"] = {"backend": "deepseek_api", "request": deepcopy(row),
                              "response": {"usage": {"prompt_tokens": 11, "completion_tokens": 2}}}
    result = context_view_evidence(row, receipt_fresh=fresh)
    assert result["views"]["provider"]["status"] == "UNKNOWN"
    assert result["metrics"]["prompt_tokens"] is None


@pytest.mark.parametrize("backend,field,stage", [
    ("deepseek_api", "request", "DEEPSEEK_SDK_REQUEST"),
    ("offline_transformers_cpu", "model_input", "TRANSFORMERS_WORKER_INPUT"),
    ("offline_transformers_cuda", "model_input", "TRANSFORMERS_WORKER_INPUT"),
    ("tau2_checkpoint_endpoint", "request", "TAU2_GENERATE_INPUT"),
])
def test_known_fresh_receipt_has_precise_capture_stage(backend, field, stage):
    row = native_row()
    request = {"messages": [{"role": "user", "content": "Captured"}], "tools": []}
    row["backend_receipt"] = {"backend": backend, field: request,
                              "response": {"usage": {"prompt_tokens": 11, "completion_tokens": 2}}}
    if backend == "tau2_checkpoint_endpoint":
        row["backend_receipt"]["request_capture"] = "TAU2_GENERATE_INPUT"
    before = deepcopy(row)
    result = context_view_evidence(row, receipt_fresh=True)
    assert result["views"]["provider"]["capture_stage"] == stage
    assert result["views"]["provider"]["refs"]["messages"] == f"/backend_receipt/{field}/messages"
    assert result["metrics"]["prompt_tokens"] == 11
    assert result["metrics"]["completion_tokens"] == 2
    assert row == before


def test_protocol_requires_native_binding_and_does_not_modify_receipt():
    row = native_row()
    provider = {"backend": "offline_transformers_cpu", "model_input": {"messages": [], "tools": []}}
    row["backend_receipt"] = adapter_receipt(row, provider)
    before = deepcopy(row)
    result = context_view_evidence(row, receipt_fresh=True)
    assert result["views"]["protocol"]["status"] == "CAPTURED"
    assert result["views"]["protocol"]["refs"]["messages"] == "/backend_receipt/model_input/messages"
    assert result["views"]["provider"]["refs"]["messages"] == "/backend_receipt/provider_receipt/model_input/messages"
    assert row == before
    row["backend_receipt"]["native_request"]["messages"][0]["content"] = "Different request"
    mismatch = context_view_evidence(row, receipt_fresh=True)
    assert mismatch["views"]["protocol"]["status"] == "UNKNOWN"
    assert mismatch["views"]["provider"]["status"] == "UNKNOWN"


@pytest.mark.parametrize("receipt", [None, "bad", [], {},
    {"backend": "unregistered_vendor", "request": {"messages": [], "tools": []}},
    {"backend": "deepseek_api", "request": {"messages": "not-list", "tools": []}},
    {"backend": "tau2_checkpoint_endpoint", "request_capture": "HTTP_WIRE", "request": {"messages": [], "tools": []}},
])
def test_unknown_or_malformed_provider_remains_unknown_without_new_failure(receipt):
    row = native_row() | {"backend_receipt": receipt, "error_type": "OriginalModelError"}
    result = context_view_evidence(row, receipt_fresh=True)
    assert result["views"]["provider"]["status"] == "UNKNOWN"
    assert row["error_type"] == "OriginalModelError"


@pytest.mark.parametrize("usage,expected", [
    ({"prompt_tokens": 0, "completion_tokens": 0}, (0, 0)),
    ({"prompt_tokens": 5}, (5, None)),
    ({"prompt_tokens": True, "completion_tokens": -1}, (None, None)),
    ({"prompt_tokens": "5", "completion_tokens": 1.5}, (None, None)),
])
def test_only_reported_nonnegative_integer_tokens_are_counted(usage, expected):
    result = context_view_evidence(native_row() | {"usage": usage})
    assert (result["metrics"]["prompt_tokens"], result["metrics"]["completion_tokens"]) == expected


@pytest.mark.parametrize("row", [None, [], "bad", {}, {"messages": [object()], "tools": []},
    {"messages": [{"role": "user", "content": float("nan")}], "tools": []}])
def test_malformed_native_evidence_is_diagnostic_only(row):
    result = context_view_evidence(row, receipt_fresh=True)
    assert result["views"]["native"]["status"] == "UNKNOWN"
    assert result["views"]["native"]["reason"]
    assert result["views"]["provider"]["status"] == "UNKNOWN"
