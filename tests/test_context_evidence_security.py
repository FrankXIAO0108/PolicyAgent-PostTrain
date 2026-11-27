"""Synthetic receipt failures must not become claims about a new request."""
from copy import deepcopy

import pytest
from tau2.data_model.message import SystemMessage, UserMessage

from agent.context import context_view_evidence
from agent.runtime import Session, extension_environment


def test_stale_failure_usage_is_not_reported_as_current_tokens():
    row = {"messages": [{"role": "user", "content": "NEW"}], "tools": [],
           "error_type": "ConnectionError", "usage": {"prompt_tokens": 111, "completion_tokens": 22},
           "backend_receipt": {"backend": "deepseek_api", "request": {"messages": [], "tools": []},
                               "response": {"usage": {"prompt_tokens": 111, "completion_tokens": 22}}}}
    before = deepcopy(row)
    evidence = context_view_evidence(row, receipt_fresh=False)
    assert row == before
    assert evidence["views"]["provider"]["status"] == "UNKNOWN"
    assert evidence["metrics"]["prompt_tokens"] is None
    assert evidence["metrics"]["completion_tokens"] is None
    assert evidence["metrics"]["token_source"] is None


def test_runtime_keeps_original_error_and_marks_stale_receipt_unknown():
    class FailingBackend:
        def __init__(self):
            self.last_receipt = {"backend": "deepseek_api", "request": {"messages": [], "tools": []},
                                 "response": {"usage": {"prompt_tokens": 111, "completion_tokens": 22}}}

        def __call__(self, **kwargs):
            raise ConnectionError("SIMULATED failure without a new receipt")

    backend = FailingBackend()
    session = Session(extension_environment(), task_id="extension:synthetic-context", proposer=backend)
    with pytest.raises(ConnectionError, match="SIMULATED"):
        session._single_propose(messages=[SystemMessage(role="system", content="Public"), UserMessage.text("New request")],
                                tools=[], model="SIMULATED")
    row = session.model_calls[-1]
    # Preserve the legacy record; only the new diagnostic refuses stale metrics.
    assert row["usage"]["prompt_tokens"] == 111
    assert row["error_type"] == "ConnectionError"
    assert row["context_views"]["views"]["provider"]["status"] == "UNKNOWN"
    assert row["context_views"]["metrics"]["prompt_tokens"] is None
