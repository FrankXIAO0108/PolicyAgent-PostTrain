import json

import pytest
from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage

from agent.local_backend import ModelProtocolError, chat_messages, parse_completion
from agent.runtime import action
from evaluation.rule_user import RuleUser


def response(text, finish="stop"):
    return {"text": text, "finish_reason": finish, "usage": {"total_tokens": 30}, "elapsed_seconds": 0.1}


def test_native_tool_parser_preserves_arguments_and_usage():
    message = parse_completion(response('<tool_call>{"name":"get_order_details","arguments":{"order_id":"#EXT001"}}</tool_call>'))
    assert message.tool_calls[0].arguments == {"order_id": "#EXT001"}
    assert message.usage["total_tokens"] == 30


@pytest.mark.parametrize("text,finish", [
    ('<tool_call>{"name":"x","arguments":{}}</tool_call>', "length"),
    ('<tool_call>{"name":"x","arguments":{}}</tool_call>Done', "stop"),
    ('<tool_call>{"name":"x","arguments":{}}</tool_call>' * 2, "stop"),
    ('<tool_call>{"name":"x","arguments":{}', "stop"),
    ('<tool_call>{"name":"x","arguments":"{}"}</tool_call>', "stop"),
    ('<think>unfinished', "stop"), ("", "stop"), ('<think>only reasoning</think>', "stop"),
])
def test_bad_completion_never_becomes_an_executable_tool(text, finish):
    with pytest.raises(ModelProtocolError):
        parse_completion(response(text, finish))


def test_text_and_closed_reasoning():
    message = parse_completion(response('<think>internal text</think>Please provide an order.'))
    assert message.content == "Please provide an order."


def test_parser_keeps_literal_tags_inside_tool_message():
    text = 'Literal </tool_call> and <think>private?</think>; status "processed".'
    call = {"name": "respond_to_user", "arguments": {"message": text}}
    parsed = parse_completion(response('<tool_call>' + json.dumps(call) + '</tool_call>'))
    assert parsed.tool_calls[0].arguments["message"] == text


def test_constrained_backend_requires_worker_validation_receipt(tmp_path, monkeypatch):
    import subprocess
    import sys
    from agent.local_backend import LocalCheckpointProposer
    popen = subprocess.Popen
    worker = '''import sys,json
print(json.dumps({"ready":True}),flush=True)
for line in sys.stdin:
 request=json.loads(line)
 assert request["output_format"]=="single_tool_json_v1"
 print(json.dumps({"text":"<tool_call>{\\"name\\":\\"respond_to_user\\",\\"arguments\\":{\\"message\\":\\"hello\\"}}</tool_call>","finish_reason":"stop"}),flush=True)
'''
    monkeypatch.setattr(subprocess, "Popen", lambda command, **kwargs:
                        popen([sys.executable, "-u", "-c", worker], **kwargs))
    with LocalCheckpointProposer(python=sys.executable, checkpoint=tmp_path,
                                 output_dir=tmp_path / "worker", timeout=5,
                                 output_format="single_tool_json_v1") as backend:
        with pytest.raises(ModelProtocolError, match="final validation"):
            backend(messages=[UserMessage.text("hello")], tools=[])
        assert backend.last_receipt["response"]["finish_reason"] == "stop"


def test_model_messages_keep_tool_binding():
    call = action("get_order_details", order_id="#EXT001")
    rows = chat_messages([UserMessage.text("check"), call,
                         ToolMessage(role="tool", id="proposal", name="get_order_details", content="{}")])
    assert rows[1]["tool_calls"][0]["function"]["arguments"] == {"order_id": "#EXT001"}
    assert rows[2]["tool_call_id"] == "proposal"


def user(change=False):
    args = {"order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"}
    spec = {"email": "aftersales@example.test", "arguments": args}
    if change:
        spec["change_to"] = args | {"item_ids": ["ext_item_1"]}
    return RuleUser(spec), args


def test_user_never_confirms_changed_or_missing_parameters():
    u, args = user()
    wrong = args | {"payment_method_id": "paypal_ext"}
    assert u.reply(AssistantMessage.text("Operation and exact parameters: " + json.dumps(wrong))) != "yes"
    assert u.reply(AssistantMessage.text("Confirm?")) != "yes"
    assert u.reply(AssistantMessage.text("Operation and exact parameters: " + json.dumps(args))) == "yes"


def test_user_changes_request_at_confirmation_not_first_arbitrary_reply():
    u, args = user(True)
    u.reply(AssistantMessage.text("What is your email?"))
    assert not u.changed
    change = u.reply(AssistantMessage.text("Operation and exact parameters: " + json.dumps(args)))
    assert "ext_item_1" in change and u.changed
    assert u.reply(AssistantMessage.text("Operation and exact parameters: " + json.dumps(args))) != "yes"
    assert u.reply(AssistantMessage.text("Operation and exact parameters: " + json.dumps(u.arguments))) == "yes"


def test_user_stops_after_receipt():
    u, _ = user()
    assert u.reply(AssistantMessage.text("Return request recorded for #EXT001")) == "/stop"


def test_user_does_not_confuse_future_or_negated_completion():
    u, _ = user()
    assert u.reply(AssistantMessage.text("Before your return request is submitted, please confirm order #EXT001, item ext_item_0, and refund method credit_card_ext.")) == "yes"
    assert u.reply(AssistantMessage.text("Your return request has not been submitted.")) != "/stop"
    assert u.reply(AssistantMessage.text("Your return request will be processed after approval.")) != "/stop"


def test_user_budget_is_distinct_from_completion():
    u, _ = user()
    u.spec["max_turns"] = 1
    u.reply(AssistantMessage.text("Please clarify."))
    assert u.reply(AssistantMessage.text("Please clarify again.")) == "/stop"
    assert u.stop_reason == "USER_TURN_BUDGET"


def test_controller_separates_narration_without_changing_action():
    from agent.runtime import Session, extension_environment
    mixed = action("find_user_id_by_email", email="aftersales@example.test")
    mixed.content = "Let me check."
    proposals = iter([mixed, action("find_user_id_by_email", email="aftersales@example.test")])
    session = Session(extension_environment(), task_id="extension:repair", proposer=lambda **kw: next(proposals))
    reply = session.turn(UserMessage.text("My email is aftersales@example.test"))
    assert reply.tool_calls and not reply.content
    assert not session.executions
    assert len(session.model_calls) == 1
    assert session.model_calls[0]["output"]["content"] == "Let me check."
    assert reply.tool_calls[0].arguments == mixed.tool_calls[0].arguments
    event = session.state.events[-1]
    assert event["raw_model_proposal"]["content"] == "Let me check."
    assert event["controller_input_proposal"]["content"] is None
    assert event["narration_suppressed"]


def test_receipt_with_courtesy_question_stops_user():
    u, _ = user()
    assert u.reply(AssistantMessage.text("Your return has been submitted successfully. Is there anything else I can help you with?")) == "/stop"
    assert u.reply(AssistantMessage.text("This return was already confirmed and submitted. Can I help with anything else?")) == "/stop"


def test_model_batch_uses_adaptive_public_user(tmp_path):
    from evaluation.regression import model_batch
    from contracts.provenance import ROOT
    config = json.loads((ROOT / "configs/aftersales_local_smoke_v1.json").read_text())
    proposals = iter([
        action("find_user_id_by_email", email="aftersales@example.test"),
        action("get_user_details", user_id="ext_user"),
        action("get_order_details", order_id="#EXT001"),
        action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext"),
    ])
    result = model_batch(config, {"model": "test"}, {}, tmp_path / "run", proposer=lambda **kw: next(proposals))
    assert result["strict_passes"] == 1
    raw = json.loads((tmp_path / "run/0.episode.json").read_text())
    assert len(raw["model_calls"]) == 4
    assert not any("user_policy" in str(c["messages"]) or "expected_order" in str(c["messages"]) for c in raw["model_calls"])
    from src.badcases.store import CaseStore
    pool = CaseStore(tmp_path / "run/badcases.sqlite3")
    cases = pool.list_cases()
    assert len(cases) == 1
    assert result["results"][0]["review_cases"]


def test_real_subprocess_transport_and_cleanup(tmp_path, monkeypatch):
    import subprocess
    import sys
    from agent.local_backend import LocalCheckpointProposer
    popen = subprocess.Popen
    worker = '''import sys,json
print(json.dumps({"ready":True}),flush=True)
for line in sys.stdin:
 data=json.loads(line)
 print(json.dumps({"text":"Please confirm.","finish_reason":"stop","usage":{"total_tokens":12}}),flush=True)
'''
    monkeypatch.setattr(subprocess, "Popen", lambda command, **kwargs:
                        popen([sys.executable, "-u", "-c", worker], **kwargs))
    with LocalCheckpointProposer(python=sys.executable, checkpoint=tmp_path,
                                 output_dir=tmp_path / "worker", timeout=5) as backend:
        message = backend(messages=[UserMessage.text("hello")], tools=[], temperature=0, seed=300)
        assert message.content == "Please confirm."
        assert backend.last_receipt["response"]["usage"]["total_tokens"] == 12
    assert backend.process.poll() is not None
    assert not backend.reader.is_alive()


def test_subprocess_timeout_stops_worker(tmp_path, monkeypatch):
    import subprocess
    import sys
    from agent.local_backend import LocalCheckpointProposer
    popen = subprocess.Popen
    worker = 'import time; print(\'{"ready":true}\',flush=True); time.sleep(30)'
    monkeypatch.setattr(subprocess, "Popen", lambda command, **kwargs:
                        popen([sys.executable, "-u", "-c", worker], **kwargs))
    with LocalCheckpointProposer(python=sys.executable, checkpoint=tmp_path,
                                 output_dir=tmp_path / "worker", timeout=1) as backend:
        with pytest.raises(TimeoutError):
            backend(messages=[UserMessage.text("hello")], tools=[])
        assert backend.process.poll() is not None
        assert backend.last_receipt["error_type"] == "TimeoutError"


def test_variant_failures_get_independent_process_budgets(tmp_path, monkeypatch):
    import evaluation.local_smoke as smoke
    from contracts.provenance import ROOT
    cfg = ROOT / "configs/aftersales_local_smoke_v1.json"
    config = json.loads(cfg.read_text())
    created = []
    class Backend:
        metadata = {"ready": True}
        def __init__(self, **kwargs):
            created.append(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(smoke, "LocalCheckpointProposer", Backend)
    monkeypatch.setattr(smoke, "provenance", lambda value: {"config": value})
    monkeypatch.setattr(smoke, "inspect_checkpoint", lambda path: {"sha256":config["expected_sha256"],"weights":[{"bytes":1}]})
    monkeypatch.setattr(smoke.subprocess, "check_output", lambda *a, **kw: '{"available":9999}')
    monkeypatch.setattr(smoke, "model_batch", lambda *a, **kw: {"runtime_errors": int(kw["variant"] == "baseline")})
    status = smoke.run(cfg, tmp_path / "run")
    assert len(created) == 2
    assert created[0]["output_dir"] != created[1]["output_dir"]
    assert status["seconds_per_variant"] == 300
    assert status["status"] == "INCOMPLETE"
