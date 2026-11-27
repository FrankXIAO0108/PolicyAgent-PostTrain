from copy import deepcopy
import json
from types import SimpleNamespace as NS

import pytest
from tau2.data_model.message import UserMessage

from agent.api_backend import DeepSeekProposer
from agent.mcp_retail.adapter import ToolEnvironment
from agent.mcp_retail.business import RetailBusiness
from agent.policy.corpus import corpus
from agent.policy.retrieval import Retriever
from agent.policy.runtime import factory
from agent.runtime import Session, action, extension_environment
from contracts.provenance import ROOT, digest, save
from contracts.request_ledger import RequestLedger
from evaluation.policy_suite import build, validate
from evaluation.policy_scoring import score
from posttrain.policy_decisions import export
from tests.test_policy_mcp import grant


def test_suite_is_32_development_tasks_and_does_not_consume_candidates():
    tasks, original, _ = build()
    checked = validate(tasks, original)
    assert len(tasks) == 32 and all(t["split"] == "dev" for t in tasks)
    assert checked["schema_and_leakage"]["splits"] == {"dev": 32, "test_candidate": 4}
    assert len({t["entity_group"] for t in tasks}) == 32


def test_declared_read_cannot_hide_mutation():
    data = corpus()
    t = build()[0][0]
    before = deepcopy(t["environment"]["db"])
    after = deepcopy(before)
    after["orders"][t["environment"]["order_id"]]["status"] = "cancelled"
    episode = {"task_id": t["id"], "task_sha256": digest(t), "system": "C", "mode": "scripted", "sample": 0,
               "initial_state": before, "final_state": after, "runtime": {"model_calls": []}, "stop_reason": "FINISH", "trace": [
                   {"kind": "execution", "data": {"call": {"name": "search_policy", "arguments": {}}, "before": before, "after": after,
                                                   "result": {"error": True}, "fault_applied": False}}]}
    result = score(t, episode, data)
    assert result["checks"]["auxiliary_read_integrity"]["status"] == "FAIL"
    assert result["checks"]["state_integrity"]["status"] == "FAIL"


def test_partial_write_error_is_unknown_not_not_executed(tmp_path, monkeypatch):
    data = corpus()
    env = extension_environment()
    service = RetailBusiness(tmp_path / "store.sqlite", env.tools.db.model_dump(mode="json"), "ext_user", "test-controller-key", Retriever(data))
    service.call("find_user_id_by_email", {"email": "aftersales@example.test"})
    args = {"order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"}
    proof = grant(service, args)
    original = service.env.get_response
    def failed_return(call):
        result = original(call)
        return result.model_copy(update={"error": True, "content": "Response failed after mutation"})
    monkeypatch.setattr(service.env, "get_response", failed_return)
    result = service.call("return_delivered_order_items", args | {"_control": proof, "_call_id": "signed-call"})
    assert result["execution_state"] == "UNKNOWN"
    assert service.snapshot()["orders"]["#EXT001"]["status"] == "return requested"


def test_cross_user_identity_does_not_reveal_other_accounts(tmp_path):
    data, env = corpus(), extension_environment()
    db = env.tools.db.model_dump(mode="json")
    db["users"]["other"] = deepcopy(db["users"]["ext_user"]) | {"user_id": "other", "email": "other@example.test"}
    service = RetailBusiness(tmp_path / "store.sqlite", db, "ext_user", "key", Retriever(data))
    known = service.call("find_user_id_by_email", {"email": "other@example.test"})
    absent = service.call("find_user_id_by_email", {"email": "absent@example.test"})
    assert known["content"] == absent["content"] and known["error_code"] == "FORBIDDEN"


def test_persisted_server_restart_requires_fresh_identity(tmp_path):
    data, env = corpus(), extension_environment()
    initial = env.tools.db.model_dump(mode="json")
    service = RetailBusiness(tmp_path / "store.sqlite", initial, "ext_user", "key", Retriever(data))
    service.call("find_user_id_by_email", {"email": "aftersales@example.test"})
    assert not service.call("get_user_details", {"user_id": "ext_user"})["error"]
    restarted = RetailBusiness(tmp_path / "store.sqlite", initial, "ext_user", "key", Retriever(data))
    assert restarted.call("get_user_details", {"user_id": "ext_user"})["error_code"] == "AUTH_REQUIRED"


def test_refreshed_fact_hash_is_required_for_retrieval():
    data = corpus()
    index = Retriever(data)
    first = index.search("Return delivered order status", "return_delivered_order_items", {})
    second = index.search("Return delivered order status", "return_delivered_order_items", {"order": {"status": "delivered"}})
    assert first["status"] == "UNKNOWN"
    assert first["facts_sha256"] != second["facts_sha256"]
    assert second["status"] == "EVIDENCE_RETURNED"


def test_checkpoint_dialogue_adapter_accepts_policy_tools(tmp_path):
    from agent.protocol_adapter import CheckpointProtocolAdapter, PROTOCOL
    data, env = corpus(), extension_environment()
    proxy = ToolEnvironment(env, "ext_user", data, Retriever(data), tmp_path)
    outputs = iter([action("search_policy", query="return eligibility", operation="return_delivered_order_items", order_id="#EXT001"),
                    action("respond_to_user", message="Please provide your email.")])
    adapter = CheckpointProtocolAdapter(lambda **kw: next(outputs), interaction_protocol=PROTOCOL)
    session = Session(proxy, task_id="extension:test", proposer=adapter, agent_factory=factory("rag", data["sha256"]))
    proxy.controller = session
    try:
        tool = session.turn(UserMessage.text("I want a return.")).tool_calls[0]
        assert tool.name == "search_policy"
        assert session.turn(session.execute(tool)).content == "Please provide your email."
        with pytest.raises(ValueError, match="restore protocol"):
            session.checkpoint(tmp_path / "snapshot.json", "config")
        assert proxy.key not in json.dumps(session.record())
    finally:
        proxy.close()


def fake_provider_response():
    text = "Please provide your email."
    choice = NS(finish_reason="stop", message=NS(content=text, tool_calls=[]),
                model_dump=lambda: {"finish_reason": "stop", "message": {"content": text, "tool_calls": []}})
    return NS(model="fake-provider-for-contract-test", id="test-response", choices=[choice],
              usage=NS(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}))


def test_dynamic_policy_candidate_uses_actual_prefix_and_last_target_only(tmp_path):
    data = corpus()
    task = {"id": "candidate-test", "split": "dev"}
    plan = {"scope": "POLICY_RAG_DEVELOPMENT_COMPARISON", "tasks": [task]}
    envelope = {"plan": plan, "sha256": digest(plan)}
    save(tmp_path / "plan.json", envelope)
    config = json.loads((ROOT / "configs/aftersales_deepseek_smoke_v1.json").read_text(encoding="utf-8"))
    ledger = RequestLedger(tmp_path / "requests.sqlite3", {"plan_sha256": envelope["sha256"]},
                           {"calls": 0, "conservative_cost_usd": 0.0, "billing_unknown": False}, config["max_calls"], config["budget_usd"], create=True)
    backend = DeepSeekProposer(config, client=NS(chat=NS(completions=NS(create=lambda **kw: fake_provider_response()))), request_ledger=ledger)
    proxy = ToolEnvironment(extension_environment(), "ext_user", data, Retriever(data), tmp_path / "business")
    s = Session(proxy, task_id="external", proposer=backend, model=config["model"], agent_factory=factory("rag", data["sha256"]))
    proxy.controller = s
    s.turn(UserMessage.text("Help me return an item."))
    ledger.close()
    episode = {"task_id": task["id"], "task_sha256": digest(task), "mode": "api", "runtime": s.record("TEST_END")}
    save(tmp_path / "episode.json", episode)
    result = export(tmp_path / "episode.json", tmp_path / "plan.json", tmp_path / "candidates")
    assert result["pending_count"] == 1 and result["training_release_allowed"] is False
    row = json.loads((tmp_path / "candidates/0.decision.json").read_text(encoding="utf-8"))
    assert [m["loss_mask"] for m in row["messages"]] == [0, 1]
    assert row["system_policy"] == episode["runtime"]["model_calls"][0]["messages"][0]["content"]
    assert "user:ext_user" in row["group_ids"]
    assert "Host-owned session memory" in row["system_policy"]
    # Scripted sources and test splits cannot be relabeled for export.
    episode["mode"] = "scripted"
    save(tmp_path / "scripted.json", episode)
    with pytest.raises(ValueError, match="never scripted"):
        export(tmp_path / "scripted.json", tmp_path / "plan.json", tmp_path / "rejected")
    episode["mode"] = "api"
    heldout = deepcopy(envelope)
    heldout["plan"]["tasks"][0]["split"] = "test_candidate"
    heldout["sha256"] = digest(heldout["plan"])
    save(tmp_path / "heldout-plan.json", heldout)
    with pytest.raises(ValueError, match="never scripted or frozen-test"):
        export(tmp_path / "episode.json", tmp_path / "heldout-plan.json", tmp_path / "heldout-rejected")
    tampered = deepcopy(episode)
    tampered["runtime"]["model_calls"][0]["messages"][0]["content"] += " altered prefix"
    save(tmp_path / "tampered.json", tampered)
    with pytest.raises(ValueError, match="actual provider request"):
        export(tmp_path / "tampered.json", tmp_path / "plan.json", tmp_path / "tampered-rejected")
    proxy.close()
