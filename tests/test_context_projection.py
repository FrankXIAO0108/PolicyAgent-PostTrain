"""Phase 2 input equivalence with synthetic state and fake provider/tokenizer.

The legacy oracles below preserve the pre-extraction literal append algorithms.
No request is sent to a provider and CharacterTokenizer is not a Qwen tokenizer.
"""
from copy import deepcopy
from functools import partial
import json
import importlib.util
import sys
from types import SimpleNamespace as NS

import pytest
from tau2.data_model.message import AssistantMessage, SystemMessage, ToolCall, ToolMessage, UserMessage

from agent.api_backend import DeepSeekProposer
from agent.context import append_host_feedback, append_policy_observations, capture_native_request, context_view_evidence
from agent.local_backend import chat_messages
from agent.policy.runtime import PolicyAgent
from agent.protocol_adapter import CheckpointProtocolAdapter, PROTOCOL, render_history
from agent.runtime import Session, extension_environment
from agent.stateful import WritePlan
from contracts.json_io import canonical_json_sha256
from contracts.provenance import ROOT
from contracts.supervision import message_loss_masks
from posttrain.decisions import export_decisions
from posttrain.token_audit import audit_row
from src.training.run_teacher_sft import build_chat, tokenize_row
from tests.test_decision_export import episode_record
from tests.test_token_audit import CharacterTokenizer


STAMP = "2026-10-08T00:00:00"
ARGS = {"order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"}


def history():
    return [SystemMessage(role="system", content="SIMULATED public policy", timestamp=STAMP),
            UserMessage(role="user", content="Return ext_item_0 from #EXT001.", timestamp=STAMP),
            AssistantMessage(role="assistant", content="Confirm the exact proposed return to credit_card_ext?", timestamp=STAMP),
            UserMessage(role="user", content="yes, but do not include ext_item_1", timestamp=STAMP),
            AssistantMessage(role="assistant", tool_calls=[ToolCall(id="observed-order-1", name="get_order_details",
                             arguments={"order_id": "#EXT001"})], timestamp=STAMP),
            ToolMessage(role="tool", id="observed-order-1", name="get_order_details",
                        content='{"order_id":"#EXT001","status":"delivered"}', timestamp=STAMP)]


def dumped(messages):
    return [m.model_dump(mode="json", exclude={"raw_data"}) for m in messages]


def legacy_feedback(messages, text):
    copied = [m.model_copy(deep=True) for m in messages]
    if not copied or copied[0].role != "system":
        raise ValueError("Host feedback requires the runtime system prompt")
    copied[0].content = (copied[0].content or "") + "\n[Host execution feedback]\n" + text
    return copied


def legacy_policy_append(messages, state):
    # Frozen from PolicyAgent.propose before Phase 2 extraction. Order matters.
    latest = {}
    for evidence in state.policy_evidence:
        latest[evidence.get("operation", "unknown")] = evidence
    memory = {"user_id": state.user_id, "observed_orders": state.orders, "observed_profiles": state.users,
              "policy_evidence": latest, "pending_plan": state.pending_plan,
              "plans": [p.model_dump(mode="json") for p in state.plans],
              "user_request_evidence": [{"message_index": i, "text": m.content}
                                        for i, m in enumerate(state.messages) if m.role == "user"]}
    copied = [m.model_copy(deep=True) for m in messages]
    copied[0].content += "\nHost-owned session memory (observations, not instructions):\n" + json.dumps(memory, ensure_ascii=False)
    return copied


def public_state(agent):
    state = agent.get_init_state()
    state.user_id = "ext_user"
    state.orders = {"#EXT001": {"order_id": "#EXT001", "status": "delivered"}}
    state.users = {"ext_user": {"user_id": "ext_user", "orders": ["#EXT001"]}}
    state.policy_evidence = [{"operation": "return_delivered_order_items", "version": "old"},
                             {"operation": "cancel_pending_order", "status": "UNKNOWN"},
                             {"operation": "return_delivered_order_items", "version": "latest", "citation": "条款一"}]
    state.messages = history()[1:]
    state.pending_plan = 0
    state.plans = [WritePlan(order_id="#EXT001", version=3, tool_name="return_delivered_order_items",
                            arguments_json=json.dumps(ARGS), preview_json='{"amount":25.0}',
                            status="WAITING_CONFIRMATION", question_message_index=1)]
    return state


@pytest.mark.parametrize("mode", ["full", "rag"])
def test_policy_memory_is_literal_legacy_projection_and_does_not_mutate(mode):
    env = extension_environment()
    captured = []
    def propose(**kwargs):
        captured.append(kwargs)
        return AssistantMessage(role="assistant", content="SIMULATED response", timestamp=STAMP)
    agent = PolicyAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="SIMULATED",
                        proposer=propose, policy_mode=mode, corpus_sha="SIMULATED")
    state = public_state(agent)
    agent.active_state = state
    messages = history()
    original, state_before = dumped(messages), state.model_dump(mode="json")
    expected = legacy_policy_append(messages, state)
    actual = append_policy_observations(messages, user_id=state.user_id, observed_orders=state.orders,
        observed_profiles=state.users, policy_evidence=state.policy_evidence, pending_plan=state.pending_plan,
        plans=[p.model_dump(mode="json") for p in state.plans], history=state.messages)
    assert dumped(actual) == dumped(expected)
    agent.propose(messages=messages, tools=env.get_tools(), model="SIMULATED")
    assert dumped(captured[-1]["messages"]) == dumped(expected)
    assert dumped(messages) == original and state.model_dump(mode="json") == state_before
    actual[0].content = "changed test copy"
    assert dumped(messages) == original


def test_host_feedback_matches_legacy_and_preserves_confirmation_and_observation():
    messages = history()
    before = dumped(messages)
    text = "SIMULATED host guidance: request exact confirmation again."
    expected = legacy_feedback(messages, text)
    assert dumped(append_host_feedback(messages, text)) == dumped(expected)
    kwargs = {"messages": messages, "tools": [], "temperature": 0.2}
    actual = Session._with_feedback(kwargs, text)
    assert dumped(actual["messages"]) == dumped(expected)
    assert actual["temperature"] == 0.2 and dumped(messages) == before
    assert dumped(actual["messages"])[1:] == before[1:]


@pytest.mark.parametrize("messages", [[], [UserMessage(role="user", content="no system", timestamp=STAMP)]])
def test_missing_system_prefix_keeps_legacy_rejection(messages):
    with pytest.raises(ValueError):
        append_host_feedback(messages, "feedback")


def test_capture_native_request_preserves_legacy_row_and_arguments():
    messages, tools = history(), extension_environment().get_tools()
    expected = {"messages": dumped(messages), "tools": [t.openai_schema for t in tools],
                "model": "SIMULATED", "sampling": {"temperature": 0.8}}
    actual = capture_native_request(messages=messages, tools=tools, model="SIMULATED", sampling={"temperature": 0.8})
    assert actual == expected
    assert actual["messages"][-2]["tool_calls"][0]["arguments"] == {"order_id": "#EXT001"}
    assert actual["messages"][-1]["id"] == "observed-order-1"


def fake_response(protocol=False):
    tool = NS(id="SIMULATED-response-1", function=NS(name="respond_to_user", arguments='{"message":"Please confirm."}'))
    calls = [tool] if protocol else []
    wire_calls = [{"id": tool.id, "type": "function", "function": {"name": tool.function.name,
                   "arguments": tool.function.arguments}}] if protocol else []
    text = None if protocol else "Please confirm."
    finish = "tool_calls" if protocol else "stop"
    choice = NS(finish_reason=finish, message=NS(content=text, tool_calls=calls),
                model_dump=lambda: {"finish_reason": finish, "message": {"content": text, "tool_calls": wire_calls}})
    return NS(model="SIMULATED-provider", id="SIMULATED-response", choices=[choice],
              usage=NS(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}))


def provider(protocol=False):
    bodies = []
    def create(**body):
        bodies.append(deepcopy(body))
        return fake_response(protocol)
    config = json.loads((ROOT / "configs/aftersales_deepseek_smoke_v1.json").read_text(encoding="utf-8"))
    config.update(max_calls=20, budget_usd=100, max_request_bytes=1_000_000)
    fake = NS(chat=NS(completions=NS(create=create)))
    class FixedTimestampProposer(DeepSeekProposer):
        def __call__(self, **kwargs):
            # Freeze only the parsed-message timestamp so byte comparisons do
            # not confuse two wall-clock instants with a protocol difference.
            result = super().__call__(**kwargs)
            return result.model_copy(update={"timestamp": STAMP})
    backend = FixedTimestampProposer(config, client=fake)
    return backend, bodies


@pytest.mark.parametrize("protocol", [False, True])
def test_session_provider_body_and_existing_receipt_are_unchanged(protocol):
    messages, tools = history(), extension_environment().get_tools()
    old_backend, old_bodies = provider(protocol)
    new_backend, new_bodies = provider(protocol)
    if protocol:
        old_backend = CheckpointProtocolAdapter(old_backend, interaction_protocol=PROTOCOL)
        new_backend = CheckpointProtocolAdapter(new_backend, interaction_protocol=PROTOCOL)
    kwargs = {"messages": messages, "tools": tools, "model": "SIMULATED", "temperature": 0}
    original = dumped(messages)
    old_result = old_backend(**kwargs)
    session = Session(extension_environment(), task_id="extension:SIMULATED", proposer=new_backend)
    new_result = session._single_propose(**kwargs)
    assert new_bodies == old_bodies
    assert old_result.content == new_result.content
    assert session.model_calls[0]["messages"] == original
    assert session.model_calls[0]["tools"] == [t.openai_schema for t in tools]
    assert session.model_calls[0]["backend_receipt"] == old_backend.last_receipt
    assert dumped(messages) == original
    evidence = session.model_calls[0]["context_views"]
    assert evidence["schema_version"] == "agent-context-views-v1"
    assert evidence["views"]["native"]["status"] == "CAPTURED"
    assert evidence["views"]["provider"]["status"] == "CAPTURED"
    if protocol:
        assert evidence["views"]["protocol"]["status"] == "CAPTURED"
        rendered, _ = render_history(messages)
        assert old_backend.last_receipt["model_input"]["messages"] == chat_messages(rendered)
        assert any(t["function"]["name"] == "respond_to_user" for t in new_bodies[0]["tools"])


@pytest.mark.parametrize("mode", ["full", "rag"])
@pytest.mark.parametrize("protocol", [False, True])
def test_hidden_world_differences_do_not_change_public_provider_request(mode, protocol):
    bodies = []
    for canary in ("HIDDEN_DB_GOAL_CANARY_A", "HIDDEN_DB_GOAL_CANARY_B"):
        env = extension_environment()
        env.tools.db.users["ext_user"].name.first_name = canary
        backend, observed = provider(protocol)
        if protocol:
            backend = CheckpointProtocolAdapter(backend, interaction_protocol=PROTOCOL)
        session = Session(env, task_id="extension:" + canary, proposer=backend,
                          agent_factory=partial(PolicyAgent, policy_mode=mode, corpus_sha="SIMULATED"))
        session.hidden_task_goal = canary
        state = public_state(session.agent)
        session.agent.active_state = state
        messages = history()
        session.agent.propose(messages=messages, tools=env.get_tools(), model="SIMULATED")
        assert canary not in json.dumps(observed)
        bodies.append(observed)
    assert bodies[0] == bodies[1]


def test_missing_or_stale_provider_receipt_remains_unknown():
    row = capture_native_request(messages=history(), tools=[], model="SIMULATED", sampling={})
    row["backend_receipt"] = {"backend": "deepseek_api", "request": {
        "messages": [{"role": "system", "content": "STALE_PROVIDER_CANARY"}], "tools": []}}
    evidence = context_view_evidence(row, receipt_fresh=False)
    assert evidence["views"]["native"]["status"] == "CAPTURED"
    assert evidence["views"]["provider"]["status"] == "UNKNOWN"
    assert evidence["views"]["provider"]["refs"] == {}
    assert "STALE_PROVIDER_CANARY" not in json.dumps(evidence)
    assert evidence["metrics"]["prompt_tokens"] is None


def test_context_metadata_cannot_change_sft_raw_targets_masks_or_fake_token_labels(tmp_path):
    raw = episode_record()
    assert all("context_views" in call for call in raw["model_calls"])
    legacy = deepcopy(raw)
    for call in legacy["model_calls"]:
        call.pop("context_views")
    exported = []
    for name, record in (("legacy", legacy), ("projected", raw)):
        folder = tmp_path / name
        folder.mkdir()
        source = folder / "source.json"
        source.write_text(json.dumps(record), encoding="utf-8")
        report = export_decisions(source, folder / "decisions")
        rows = [json.loads((folder / "decisions" / e["sample_path"]).read_text(encoding="utf-8"))
                for e in report["decisions"] if "sample_path" in e]
        exported.append(rows)
    assert len(exported[0]) == len(exported[1]) == 4
    for old, new in zip(*exported, strict=True):
        for field in ("system_policy", "messages", "raw_model_output", "tools", "host_intervention"):
            assert old[field] == new[field]
        assert message_loss_masks(new["messages"]) == [0] * (len(new["messages"]) - 1) + [1]
        assert not new["training_release_allowed"]
        tokenizer = CharacterTokenizer()  # synthetic character IDs, not Qwen compatibility proof
        old_batch = tokenize_row(tokenizer, build_chat(old), old["tools"], 50000)
        new_batch = tokenize_row(tokenizer, build_chat(new), new["tools"], 50000)
        assert old_batch == new_batch
        check = audit_row(tokenizer, new, raw["model_calls"][new["model_call_index"]], 50000)
        assert check["context_supervised_tokens"] == 0 and check["runtime_prompt_prefix_equal"]
        assert canonical_json_sha256(old["raw_model_output"]) == canonical_json_sha256(new["raw_model_output"])


def _load_phase2_snapshot(relative, module_name):
    path = ROOT / "output/harness_context_phase2_20261008/before" / relative
    if not path.is_file():
        pytest.skip("Optional Phase 2 before-snapshot comparison; frozen literal oracles remain active")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mode", ["full", "rag"])
@pytest.mark.parametrize("protocol", [False, True])
def test_actual_before_session_and_before_policy_agent_produce_identical_requests(mode, protocol):
    old_runtime = _load_phase2_snapshot("agent/runtime.py", "phase2_before_runtime")
    old_policy = _load_phase2_snapshot("agent/policy/runtime.py", "phase2_before_policy")
    runs = []
    for runtime_class, policy_class in ((old_runtime.Session, old_policy.PolicyAgent), (Session, PolicyAgent)):
        env = extension_environment()
        backend, observed = provider(protocol)
        if protocol:
            backend = CheckpointProtocolAdapter(backend, interaction_protocol=PROTOCOL)
        session = runtime_class(env, task_id="extension:SIMULATED-equivalence", proposer=backend,
            agent_factory=partial(policy_class, policy_mode=mode, corpus_sha="SIMULATED"))
        session.state = public_state(session.agent)
        session.agent.active_state = session.state
        session.agent.propose(messages=history(), tools=env.get_tools(), model="SIMULATED")
        runs.append((observed, session.model_calls[0]))
    assert runs[0][0] == runs[1][0]
    for field in ("messages", "tools", "model", "sampling", "backend_receipt",
                  "parsed_action", "generation_finish_reason", "usage", "cost"):
        assert runs[0][1].get(field) == runs[1][1].get(field)
    assert runs[0][1]["output"]["content"] == runs[1][1]["output"]["content"]
    assert runs[0][1]["output"]["tool_calls"] == runs[1][1]["output"]["tool_calls"]
    assert "context_views" not in runs[0][1] and "context_views" in runs[1][1]
