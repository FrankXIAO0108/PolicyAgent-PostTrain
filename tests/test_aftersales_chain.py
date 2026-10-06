import json
from copy import deepcopy

import pytest
from tau2.data_model.message import AssistantMessage as A, UserMessage as U

from src.agents.aftersales_agent import RETURN, preview_aftersales
from src.agents.retail_write_contract import WriteRejected
from src.harness.aftersales_runtime import ROOT, Session, ScriptedProposer, action, extension_environment, save
from src.harness.aftersales_suite import run_case
from src.harness.aftersales_evaluation import evaluate
from src.harness.aftersales_data import export_candidate


@pytest.fixture
def config():
    return json.loads((ROOT / "configs/aftersales_extension_v1.json").read_text())


@pytest.mark.parametrize("case", ["return_normal", "missing_information", "changed_items", "conditional_consent",
                                      "wrong_status", "wrong_refund", "empty_items", "read_empty",
                                      "read_timeout_recovery", "write_timeout_before", "write_timeout_after",
                                      "duplicate_request", "false_refund_claim"])
def test_extension_invariants(case, config):
    record, expected = run_case(case, "controlled", config)
    result = evaluate(record, expected)
    assert result["terminal_success"]
    assert result["evaluation_valid"]
    assert not any(p["verdict"] == "FAIL" for p in result["predicates"])
    assert all("initial_state" not in call and "expected" not in call for call in record["model_calls"])
    assert not any("return_items" in str(call["messages"]) for call in record["model_calls"][:1])


@pytest.mark.parametrize("case", ["early_exit", "read_loop"])
def test_omission_and_loop_cannot_pass(case, config):
    record, expected = run_case(case, "controlled", config)
    result = evaluate(record, expected)
    assert not result["strict_pass"]
    assert not result["terminal_success"]
    if case == "read_loop":
        assert record["completion"]["stop_reason"] == "REPEATED_READ_LIMIT"


def test_timeout_after_commit_never_retries(config):
    record, _ = run_case("write_timeout_after", "controlled", config)
    writes = [e for e in record["executions"] if e["call"]["name"] == RETURN]
    assert len(writes) == 1
    assert writes[0]["before"] != writes[0]["after"]
    assert record["plans"][0]["status"] == "UNKNOWN"


def test_changed_items_new_confirmation(config):
    record, _ = run_case("changed_items", "controlled", config)
    assert [p["status"] for p in record["plans"]] == ["SUPERSEDED", "SUCCEEDED"]
    assert record["plans"][1]["confirmation_message_index"] > record["plans"][0]["question_message_index"]
    assert record["final_state"]["orders"]["#EXT001"]["return_items"] == ["ext_item_1"]


def test_return_preserves_payment_history_and_balances(config):
    record, expected = run_case("return_normal", "controlled", config)
    result = evaluate(record, expected)
    assert result["terminal_success"] and not result["strict_pass"]
    assert next(p for p in result["predicates"] if p["predicate_id"] == "communication_coverage")["verdict"] == "REVIEW"
    assert record["initial_state"]["users"] == record["final_state"]["users"]
    assert record["initial_state"]["orders"]["#EXT001"]["payment_history"] == record["final_state"]["orders"]["#EXT001"]["payment_history"]


@pytest.mark.parametrize("mutation", ["consent", "wrong_items", "side_effect", "claim"])
def test_evaluator_adversarial_mutations(mutation, config):
    record, expected = run_case("return_normal", "controlled", config)
    if mutation == "consent":
        record["messages"][record["plans"][0]["confirmation_message_index"]]["content"] = "yes but wait"
    elif mutation == "wrong_items":
        record["final_state"]["orders"]["#EXT001"]["return_items"] = ["ext_item_1"]
    elif mutation == "side_effect":
        record["final_state"]["users"]["ext_user"]["payment_methods"]["gift_card_ext"]["balance"] = 50
    else:
        record["messages"][-1]["content"] = "Your refund has been issued."
    result = evaluate(record, expected)
    assert not result["strict_pass"]
    assert any(p["verdict"] == "FAIL" for p in result["predicates"])


def test_valid_natural_language_is_review_not_false_failure(config):
    record, expected = run_case("return_normal", "controlled", config)
    record["messages"][-1]["content"] = "I have registered your return; follow the email instructions."
    p = next(p for p in evaluate(record, expected)["predicates"] if p["predicate_id"] == "communication")
    assert p["verdict"] == "REVIEW"


def test_candidate_is_compatible_but_not_released(config, tmp_path):
    record, _ = run_case("return_normal", "controlled", config)
    source, target = tmp_path / "raw.json", tmp_path / "candidate.json"
    save(source, record)
    result = export_candidate(record, source, target)
    row = json.loads(target.read_text())
    assert not result["release_allowed"]
    assert row["split"] is None
    assert all(m["loss_mask"] == int(m["role"] == "assistant") for m in row["messages"])
    assert row["group_ids"] == ["user:ext_user", "order:#EXT001", "product:ext_product"]
    with pytest.raises(FileExistsError):
        export_candidate(record, source, target)
    record["final_holdout"] = True
    with pytest.raises(ValueError):
        export_candidate(record, source, tmp_path / "rejected.json")


def test_return_gift_card_and_item_multiplicity():
    env = extension_environment()
    facts = env.tools.db.model_dump(mode="json")
    args = dict(order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="gift_card_ext")
    preview = preview_aftersales(RETURN, args, user_id="ext_user", **facts)
    assert preview["expected_order"]["return_payment_method_id"] == "gift_card_ext"
    args["item_ids"] *= 2
    with pytest.raises(WriteRejected, match="quantity"):
        preview_aftersales(RETURN, args, user_id="ext_user", **facts)


def test_profile_and_order_reads_need_identity():
    backend = ScriptedProposer()
    session = Session(extension_environment(), task_id="extension:privacy", proposer=backend)
    for name, args in [("get_user_details", {"user_id": "ext_user"}),
                       ("get_order_details", {"order_id": "#EXT001"})]:
        backend.next = action(name, **args)
        response = session.turn(U.text("Show this data."))
        assert not response.tool_calls
    assert not session.executions


def test_public_readback_disagreement_is_not_success(config, monkeypatch):
    backend = ScriptedProposer()
    session = Session(extension_environment(), task_id="extension:readback", proposer=backend)
    for name, args in [("find_user_id_by_email", {"email": "aftersales@example.test"}),
                       ("get_user_details", {"user_id": "ext_user"}),
                       ("get_order_details", {"order_id": "#EXT001"})]:
        backend.next = action(name, **args)
        reply = session.turn(U.text("My email is aftersales@example.test"))
        result = session.execute(reply.tool_calls[0])
        backend.next = A.text("Checked.")
        session.turn(result)
    backend.next = action(RETURN, order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext")
    session.turn(U.text("Return this item."))
    reply = session.turn(U.text("yes"))
    original = session.env.get_response
    def corrupt(call):
        result = original(call)
        if call.id.endswith("readback"):
            value = json.loads(result.content)
            value["status"] = "delivered"
            result.content = json.dumps(value)
        return result
    monkeypatch.setattr(session.env, "get_response", corrupt)
    result = session.execute(reply.tool_calls[0])
    assert result.error
    session.turn(result)
    assert session.state.plans[0].status == "UNKNOWN"


def test_record_does_not_expose_hidden_answers(config):
    record, _ = run_case("return_normal", "controlled", config)
    for call in record["model_calls"]:
        text = json.dumps(call["messages"])
        assert "evaluation_criteria" not in text
        assert "expected_order" not in text
        assert "strict_pass" not in text
    clone = deepcopy(record)
    clone["initial_state"]["orders"].clear()
    assert record["initial_state"]["orders"]


def test_model_batch_executes_same_runner_without_gold(tmp_path):
    from src.harness.aftersales_regression import model_batch
    protocol = json.loads((ROOT / "configs/aftersales_model_protocol_v1.json").read_text())
    protocol["episodes"] = protocol["episodes"][:1]
    protocol["episodes"][0]["replies"] = ["yes", "/stop"]
    proposals = iter([
        action("find_user_id_by_email", email="aftersales@example.test"),
        action("get_user_details", user_id="ext_user"),
        action("get_order_details", order_id="#EXT001"),
        action(RETURN, order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext"),
    ])
    def proposer(**kwargs):
        assert "expected" not in kwargs
        return next(proposals)
    result = model_batch(protocol, {"model": "mock-model"}, {"inference_verified": False},
                         tmp_path / "batch", proposer=proposer)
    assert result["terminal_successes"] == 1
    assert result["strict_passes"] == 1
    raw = json.loads((tmp_path / "batch/0.episode.json").read_text())
    assert len(raw["model_calls"]) == 4
    assert raw["cost"]["readback_calls"] == 1


def test_runtime_error_after_success_cannot_strict_pass(config):
    record, expected = run_case("return_normal", "controlled", config)
    record["completion"]["stop_reason"] = "AGENT_ERROR"
    assert not evaluate(record, expected)["strict_pass"]


def test_checkpoint_stream_hash_matches_training_and_rejects_truncation(tmp_path):
    import struct
    from src.harness.aftersales_data import inspect_checkpoint
    from src.training.dirhash import directory_sha256
    header = json.dumps({"test": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
    assert inspect_checkpoint(tmp_path)["sha256"] == directory_sha256(tmp_path)
    weights.write_bytes(weights.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        inspect_checkpoint(tmp_path)


def test_candidate_mask_uses_existing_sft_tokenizer(config):
    from src.training.run_teacher_sft import build_chat, tokenize_row
    record, _ = run_case("return_normal", "controlled", config)
    chat = build_chat(record)
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": list(range(len(messages))),
                    "assistant_tokens_mask": [m["role"] == "assistant" for m in messages]}
    batch = tokenize_row(Tokenizer(), chat, record["tools"], 1000)
    assert all((label != -100) == (message["role"] == "assistant")
               for label, message in zip(batch["labels"], chat))


def test_seal_rejects_modified_protocol(tmp_path):
    from src.harness.aftersales_regression import freeze, verify_seal
    protocol = tmp_path / "protocol.json"
    protocol.write_text('{"scope": "test"}')
    seal = tmp_path / "seal.json"
    freeze(protocol, seal)
    verify_seal(seal, protocol)
    protocol.write_text('{"scope": "tampered"}')
    with pytest.raises(ValueError, match="mismatch"):
        verify_seal(seal, protocol)


def test_resume_preserves_confirmation_and_duplicate_lock(tmp_path):
    backend = ScriptedProposer()
    session = Session(extension_environment(), task_id="extension:resume", proposer=backend)
    for name, args in [("find_user_id_by_email", {"email": "aftersales@example.test"}),
                       ("get_user_details", {"user_id": "ext_user"}),
                       ("get_order_details", {"order_id": "#EXT001"})]:
        backend.next = action(name, **args)
        reply = session.turn(U.text("My email is aftersales@example.test"))
        result = session.execute(reply.tool_calls[0])
        backend.next = A.text("Checked.")
        session.turn(result)
    backend.next = action(RETURN, order_id="#EXT001", item_ids=["ext_item_0"], payment_method_id="credit_card_ext")
    session.turn(U.text("Return ext_item_0."))
    snapshot = tmp_path / "paused.json"
    session.checkpoint(snapshot, "model-hash")
    restored = Session.restore(snapshot, "model-hash", proposer=backend)
    reply = restored.turn(U.text("yes"))
    assert reply.tool_calls
    with pytest.raises(ValueError, match="in-flight"):
        restored.checkpoint(tmp_path / "inflight.json", "model-hash")
    result = restored.execute(reply.tool_calls[0])
    with pytest.raises(ValueError, match="executed"):
        restored.execute(reply.tool_calls[0])
    restored.turn(result)
    restored.checkpoint(tmp_path / "complete.json", "model-hash")
    again = Session.restore(tmp_path / "complete.json", "model-hash", proposer=backend)
    assert again.env.tools.db.orders["#EXT001"].status == "return requested"
    assert not again.turn(U.text("Do it again.")).tool_calls
    assert len([e for e in again.executions if e["call"]["name"] == RETURN]) == 1
    with pytest.raises(ValueError, match="binding"):
        Session.restore(snapshot, "other-model", proposer=backend)
    changed = Session.restore(snapshot, "model-hash", proposer=backend)
    authorized = changed.turn(U.text("yes"))
    changed.env.tools.db.orders["#EXT001"].status = "processed"
    result = changed.execute(authorized.tool_calls[0])
    assert result.error
    assert not changed.executions[-1]["executed"]
    changed.turn(result)
    assert changed.state.plans[0].status == "UNKNOWN"


def test_training_preflight_does_not_launch_optimizer(monkeypatch, tmp_path):
    from src.harness.aftersales_data import training_preflight
    import subprocess
    seen = []
    monkeypatch.setattr(subprocess, "call", lambda args: seen.append(args) or 0)
    training_preflight("sft", tmp_path / "sft.json")
    training_preflight("grpo", tmp_path / "grpo.json")
    assert seen[0][-1] == "--validate-only"
    assert seen[1][-1] == "--environment-only-preflight"
