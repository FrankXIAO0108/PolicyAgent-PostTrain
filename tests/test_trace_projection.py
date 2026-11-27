"""Synthetic projections matching five recorded producer formats, no API/DB use.

Shape witnesses: Session.record; RetailAgenticEnvironment._persist_rollout;
goalbench.runner.episode; goalbench_next.kernel.execute; CaseService.trace and
Database.audit. These fixtures are deliberately not human-reviewed trajectories.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from contracts.json_io import canonical_json_sha256
from contracts.provenance import digest
from contracts.trace import TraceBundle, verify_sources
from evaluation.trace_projection import project_source, public_model_views, write_projection


PRIVATE_DB = "SIMULATED_HIDDEN_DB_CANARY_9413"
PRIVATE_GOAL = "SIMULATED_HIDDEN_GOAL_CANARY_8314"
FUTURE_USER = "SIMULATED_FUTURE_USER_CANARY_7134"
TOOLS = [{"type": "function", "function": {"name": "get_order_details",
          "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                         "required": ["order_id"]}}}]
REQUEST = [{"role": "system", "content": "SIMULATED public retail policy"},
           {"role": "user", "content": "Please check #SIM-1."}]
CALL = {"id": "sim-call-1", "name": "get_order_details", "arguments": {"order_id": "#SIM-1"}}
PROPOSAL = {"role": "assistant", "content": None, "tool_calls": [CALL]}
RESULT = {"role": "tool", "id": "sim-call-1", "name": "get_order_details",
          "content": '{"order_id":"#SIM-1","status":"pending"}', "error": False}
MODEL_CALL = {"messages": REQUEST, "tools": TOOLS, "model": "SIMULATED-api-model",
              "sampling": {"temperature": 0}, "output": PROPOSAL,
              "elapsed_seconds": 0.2, "backend_receipt": {"backend": "deepseek_api",
              "request": {"messages": REQUEST, "tools": TOOLS},
              "response": {"finish_reason": "tool_calls"}}}


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def session_record():
    host_reply = {"role": "assistant", "content": "The order is pending."}
    return deepcopy({
        "schema_version": "aftersales-episode-v1", "run_id": "SIMULATED-run-1",
        "episode_id": "SIMULATED-episode-1", "task_id": "extension:SIMULATED-task",
        "usage_role": "DEVELOPMENT", "source_split": "UNKNOWN", "variant": "controlled",
        "guard_mode": "ENFORCE", "model": "SIMULATED-api-model", "sampling": {"temperature": 0},
        "system_policy": REQUEST[0]["content"], "tools": TOOLS,
        "messages": [REQUEST[1], PROPOSAL, RESULT, host_reply,
                     {"role": "user", "content": FUTURE_USER}],
        "model_calls": [MODEL_CALL],
        "events": [{"raw_model_proposal": PROPOSAL, "returned": PROPOSAL, "decision": "READ"},
                   {"raw_model_proposal": None, "returned": host_reply, "decision": "HOST_REPLY"}],
        "executions": [{"call": CALL, "result": RESULT, "underlying_result": RESULT,
                        "before": {"private": PRIVATE_DB}, "after": {"private": PRIVATE_DB},
                        "executed": True, "message_index": 1, "elapsed_seconds": 0.1}],
        "initial_state": {"private": PRIVATE_DB}, "final_state": {"private": PRIVATE_DB},
        "completion": {"stop_reason": "USER_STOP", "turn_end_is_task_success": False},
        "cost": {"model_calls": 1}, "plans": [],
        "hidden_goal": PRIVATE_GOAL,
    })


def rl_records():
    messages = [{"role": "assistant", "content": "Hi! How can I help you today?"},
                REQUEST[1], PROPOSAL, RESULT]
    state = {"agent": {"private": PRIVATE_DB}}
    completion = {"stop_reason": "MODEL_EOS_BEFORE_USER_STOP", "user_stopped": False,
                  "model_tokens_retained": 8, "observation_tokens_retained": 12}
    reward = {"reward": 0.2, "components": {"progress": {"value": 0.2}}}
    evidence = deepcopy({
        "schema_version": "retail-agentic-rollout-evidence-v1", "task_id": "113",
        "user_seed": 7, "rollout_stage": "FULL_TASK", "initial_state": state, "final_state": state,
        "state_diff": [], "state_hashes": {"initial_sha256": canonical_json_sha256(state),
                                             "final_sha256": canonical_json_sha256(state)},
        "tool_trace": [{"message_index": 2, "call_id": CALL["id"], "name": CALL["name"],
                        "arguments": CALL["arguments"], "result": {"content": RESULT["content"], "error": False}}],
        "terminal_evaluator": reward, "completion": completion, "hidden_user_scenario_persisted": False,
        "episode_protocol_violations": [],
    })
    evidence["evidence_sha256"] = canonical_json_sha256(evidence)
    raw = deepcopy({
        "schema_version": "retail-agentic-rollout-v2", "task_id": "113", "user_seed": 7,
        "rollout_stage": "FULL_TASK", "messages": messages, "reward": reward, "completion": completion,
        "evidence_sha256": evidence["evidence_sha256"], "elapsed_seconds": 1.5,
        "customer_turns": 0, "tool_calls": 1, "hidden_user_scenario_persisted": False,
        "episode_protocol_violations": [],
    })
    return raw, evidence


def goalbench_record(version):
    runtime = session_record()
    if version == 1:
        trace = [{"kind": "user", "text": REQUEST[1]["content"], "event_id": None},
                 {"kind": "assistant", "text": "", "tool_calls": [CALL]},
                 {"kind": "execution", "data": runtime["executions"][0]}]
    else:
        decision = {"text": "", "actions": [CALL], "proposal": None, "finish": None,
                    "audit": {"model_calls": [MODEL_CALL]}}
        trace = [{"kind": "user", "text": REQUEST[1]["content"], "event_id": None},
                 {"kind": "assistant", "data": decision, "raw_adapter_decision": decision},
                 {"kind": "execution", "call": CALL, "effect": "read", "result": RESULT,
                  "underlying_result": RESULT, "executed": True,
                  "before": runtime["initial_state"], "after": runtime["final_state"]}]
        runtime = {"model_calls": [MODEL_CALL]}
    return deepcopy({"schema": f"goalbench-episode-v{version}", "task_id": "SIMULATED-goal-task",
                     "task_sha256": "a" * 64, "system": "controlled", "sample": 0, "mode": "api",
                     "domain": "retail", "trace": trace, "runtime": runtime,
                     "initial_state": {"private": PRIVATE_DB}, "final_state": {"private": PRIVATE_DB},
                     "hidden_goal": PRIVATE_GOAL, "user_events": [{"goal_patch": PRIVATE_GOAL}],
                     "stop_reason": "USER_STOP", "error_type": None, "model_error_type": None,
                     "cost": {"model_calls": 1}})


def case_record():
    trace = []
    previous = None
    details = [
        {"role": "model_request", "content": "", "detail": {
            "messages": REQUEST, "tools": TOOLS, "model": "SIMULATED-case-model"}},
        {"role": "model_proposal", "content": "", "detail": {
            "tool_calls": [CALL], "model": "SIMULATED-case-model", "ordinal": 0}},
        # The native journal has NO call_id on this result. Same name is not proof.
        {"role": "tool_result", "content": RESULT["content"],
         "detail": {"name": CALL["name"], "error": False}},
    ]
    for i, data in enumerate(details):
        value = {"kind": "CONVERSATION", "actor": "SIMULATED/customer/test", "data": {
            **data, "timestamp": 1000 + i, "content_truncated": False}, "previous_hash": previous}
        value["hash"] = digest(value)
        previous = value["hash"]
        trace.append({"sequence": i + 1, **value})
    return deepcopy({"case": {"case_id": "SIMULATED-case-1", "state": "UNKNOWN", "version": 3,
                                "facts": {"private": PRIVATE_DB}},
                     "trace": trace, "merchant_operation": {"hidden_goal": PRIVATE_GOAL},
                     "delivered_text": "Awaiting reconciliation."})


@pytest.fixture(params=["session", "rl", "goalbench_v1", "goalbench_v2", "case"])
def input_source(tmp_path, request):
    name = request.param
    if name == "rl":
        raw, evidence = rl_records()
        return name, jsonl(tmp_path / "raw_rollouts.jsonl", [raw]), {
            "evidence_path": jsonl(tmp_path / "rollout_evidence.jsonl", [evidence])}
    payload = {"session": session_record, "goalbench_v1": lambda: goalbench_record(1),
               "goalbench_v2": lambda: goalbench_record(2), "case": case_record}[name]()
    return name, write(tmp_path / "episode.json", payload), {}


def test_projection_is_repeatable_and_sources_unchanged(input_source):
    _, source, kwargs = input_source
    paths = [source, *kwargs.values()]
    original = {p: p.read_bytes() for p in paths}
    first = project_source(source, **kwargs)
    second = project_source(source, **kwargs)
    assert isinstance(first, TraceBundle)
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    assert {p: p.read_bytes() for p in paths} == original
    verify_sources(first)
    assert first.events and all(event.source_refs for event in first.events)
    assert first.manifest.training_release_allowed is False
    assert first.manifest.review_status == "NOT_REVIEWED"
    assert first.manifest.ordering == "DERIVED_PARTIAL"


def test_only_recorded_public_requests_are_model_views(input_source):
    name, source, kwargs = input_source
    bundle = project_source(source, **kwargs)
    views = public_model_views(bundle)
    serialized = json.dumps(views, ensure_ascii=False)
    for canary in (PRIVATE_DB, PRIVATE_GOAL, FUTURE_USER):
        assert canary not in serialized
    if name == "rl":
        assert views == []
        assert bundle.manifest.missing
        assert not any(e.kind == "model_request" and e.origin == "MODEL" for e in bundle.events)
        assert not any(e.kind == "model_proposal" and e.origin == "MODEL" for e in bundle.events)
    else:
        assert len(views) == 1
        assert views[0]["messages"] == REQUEST
        assert views[0]["tools"] == TOOLS
        requests = [e for e in bundle.events if e.kind == "model_request"]
        assert len(requests) == 1
        assert requests[0].visibility == "MODEL_PUBLIC"


def test_model_and_guard_metadata_are_not_invented(input_source):
    name, source, kwargs = input_source
    manifest = project_source(source, **kwargs).manifest
    if name in {"session", "goalbench_v1"}:
        assert manifest.model == "SIMULATED-api-model"
        assert manifest.guard_mode == "ENFORCE"
    if name == "rl":
        assert manifest.model == "UNKNOWN"
        assert manifest.guard_mode in {"AUDIT", "UNKNOWN"}
        assert all(value in {None, "UNKNOWN"} for key, value in manifest.training_binding.items()
                   if key in {"group_id", "sample_id", "update_id"})


def test_modified_original_invalidates_bound_projection(input_source):
    _, source, kwargs = input_source
    bundle = project_source(source, **kwargs)
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash"):
        verify_sources(bundle)


def test_write_requires_new_directory_and_keeps_original(tmp_path):
    source = write(tmp_path / "original" / "episode.json", session_record())
    original = source.read_bytes()
    bundle = project_source(source)
    with pytest.raises((ValueError, FileExistsError)):
        write_projection(bundle, source.parent)
    assert source.read_bytes() == original
    output = tmp_path / "projection"
    result = write_projection(bundle, output)
    assert isinstance(result, dict) and any(output.iterdir())
    with pytest.raises((ValueError, FileExistsError)):
        write_projection(bundle, output)
    assert source.read_bytes() == original


@pytest.mark.parametrize("mutation", ["task", "seed", "hash", "tool_call"])
def test_rl_sidecar_must_bind_exact_record(tmp_path, mutation):
    raw, evidence = rl_records()
    if mutation == "task":
        evidence["task_id"] = "44"
    elif mutation == "seed":
        evidence["user_seed"] = 999
    elif mutation == "hash":
        evidence["state_diff"] = [{"after": "tampered"}]
    else:
        evidence["tool_trace"][0]["call_id"] = "WRONG_CALL"
    if mutation != "hash":
        evidence.pop("evidence_sha256")
        evidence["evidence_sha256"] = canonical_json_sha256(evidence)
        raw["evidence_sha256"] = evidence["evidence_sha256"]
    source = jsonl(tmp_path / "raw.jsonl", [raw])
    sidecar = jsonl(tmp_path / "evidence.jsonl", [evidence])
    with pytest.raises(ValueError):
        project_source(source, evidence_path=sidecar)


@pytest.mark.parametrize("version", [1, 2])
def test_goalbench_duplicate_model_call_views_are_not_double_counted(tmp_path, version):
    source = write(tmp_path / "episode.json", goalbench_record(version))
    bundle = project_source(source)
    assert len([e for e in bundle.events if e.kind == "model_request"]) == 1
    assert len([e for e in bundle.events if e.kind == "model_proposal"]) == 1
    assert len(public_model_views(bundle)) == 1


def test_case_result_without_call_id_is_not_matched_by_name(tmp_path):
    source = write(tmp_path / "case.json", case_record())
    bundle = project_source(source)
    results = [e for e in bundle.events if e.kind == "tool_result"]
    assert len(results) == 1
    assert results[0].payload.get("call_id") in {None, "UNKNOWN"}
    assert not results[0].caused_by
    assert bundle.manifest.missing


def test_jsonl_record_index_selects_one_episode(tmp_path):
    raw, evidence = rl_records()
    second, second_evidence = deepcopy(raw), deepcopy(evidence)
    second["task_id"] = second_evidence["task_id"] = "44"
    second_evidence.pop("evidence_sha256")
    second_evidence["evidence_sha256"] = canonical_json_sha256(second_evidence)
    second["evidence_sha256"] = second_evidence["evidence_sha256"]
    source = jsonl(tmp_path / "raw.jsonl", [raw, second])
    sidecar = jsonl(tmp_path / "evidence.jsonl", [evidence, second_evidence])
    first = project_source(source, record_index=0, evidence_path=sidecar)
    second_bundle = project_source(source, record_index=1, evidence_path=sidecar)
    assert first.manifest.task_id == "113"
    assert second_bundle.manifest.task_id == "44"
    assert first.manifest.episode_id != second_bundle.manifest.episode_id
    verify_sources(first)
    verify_sources(second_bundle)


def test_tampered_sidecar_is_not_hidden_by_public_view(tmp_path):
    raw, evidence = rl_records()
    source = jsonl(tmp_path / "raw.jsonl", [raw])
    sidecar = jsonl(tmp_path / "evidence.jsonl", [evidence])
    bundle = project_source(source, evidence_path=sidecar)
    sidecar.write_bytes(sidecar.read_bytes() + b" ")
    with pytest.raises(ValueError):
        verify_sources(bundle)


def test_file_hash_references_bind_raw_bytes(tmp_path):
    source = write(tmp_path / "episode.json", session_record())
    bundle = project_source(source)
    refs = [ref for ref in bundle.manifest.sources if Path(ref.path).resolve() == source.resolve()]
    assert refs
    assert refs[0].sha256.upper() == hashlib.sha256(source.read_bytes()).hexdigest().upper()
