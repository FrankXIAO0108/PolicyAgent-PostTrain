import time

import pytest

from evaluation.checkpoint_reeval import BudgetedProposer, expand


def test_repeat_expansion_preserves_original_and_is_unique():
    original = {"episodes": [{"task_id": "extension:x", "opening": "hello"}]}
    expanded = expand(original, 2)
    assert [e["task_id"] for e in expanded["episodes"]] == ["extension:x:repeat0", "extension:x:repeat1"]
    assert original["episodes"][0]["task_id"] == "extension:x"


def test_budget_never_invokes_backend_after_limit():
    calls = []
    runner = BudgetedProposer(lambda **kw: calls.append(1), 1, time.monotonic() + 60)
    runner()
    with pytest.raises(TimeoutError):
        runner()
    assert calls == [1]


def test_failed_request_keeps_receipt_and_consumes_budget():
    class Backend:
        last_receipt = {"error_type": "TimeoutError"}
        def __call__(self, **kw):
            raise TimeoutError()
    runner = BudgetedProposer(Backend(), 1, time.monotonic() + 60)
    with pytest.raises(TimeoutError):
        runner()
    assert runner.last_receipt == {"error_type": "TimeoutError"}
    assert runner.calls == 1


def test_expired_budget_does_not_send_request():
    runner = BudgetedProposer(lambda **kw: pytest.fail("must not call"), 1, time.monotonic() - 1)
    with pytest.raises(TimeoutError):
        runner()
