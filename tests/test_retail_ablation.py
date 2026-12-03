import gzip
import json

import pytest

from research_infra import retail_ablation as retail
from research_infra.tracker import read_json, sha256


@pytest.fixture
def runtime(monkeypatch):
    pytest.importorskip("tau2")
    monkeypatch.syspath_prepend(str(retail.RELEASE))


def run(path, tasks, tools="all", role="proposer_only"):
    return retail._process({"operation": "run", "suite_path": str(retail.DEFAULT_SUITE),
                            "output": str(path), "task_ids": tasks, "tool_access": tools, "agent_role": role,
                            "limits": retail.LIMITS, "seed": 0})


def episodes(path):
    with gzip.open(path / retail.RAW, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def test_scope_and_single_factor_variants(runtime, tmp_path):
    tasks = retail.retail_tasks()
    assert len(tasks) == 20 and len(set(tasks)) == 20
    with pytest.raises(ValueError, match="development fixtures"):
        retail._select(retail.DEFAULT_SUITE, ["candidate_0"])
    relocated = tmp_path / "public.json"
    relocated.write_text(json.dumps(read_json(retail.DEFAULT_SUITE)), encoding="utf-8")
    assert retail._select(relocated, [tasks[0]])[0]["id"] == tasks[0]
    modified = tmp_path / "other.json"
    modified.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="released synthetic"):
        retail._select(modified, tasks)
    with pytest.raises(ValueError, match="Unknown retail"):
        retail._registry("all", "injected")


def test_tool_access_controls_schema_and_executor(runtime, tmp_path):
    from goalbench_next.contracts import Action

    tasks = ["side_question", "feasible_exchange"]
    full, masked = tmp_path / "full", tmp_path / "masked"
    baseline = run(full, tasks)
    ablated = run(masked, tasks, tools="without_product_details")
    assert baseline["metrics"]["terminal_pass_tasks"] == 2
    assert ablated["metrics"]["terminal_pass_tasks"] == 1
    assert ablated["metrics"]["unavailable_tool_requests"] == 1
    a, b = (read_json(p / retail.SUMMARY) for p in (full, masked))
    assert set(a["offered_tools"]) - set(b["offered_tools"]) == {retail.PRODUCT_TOOL}
    assert b["public_policy_sha256"] == a["public_policy_sha256"]
    assert [r["initial_state_sha256"] for r in a["tasks"]] == [r["initial_state_sha256"] for r in b["tasks"]]
    raw = episodes(masked)[1]["episode"]
    assert not any(r["call"]["name"] == retail.PRODUCT_TOOL for r in raw["trace"] if r["kind"] == "execution")
    assert raw["initial_state"] == raw["final_state"]
    gate = [r["data"]["audit"]["tool_gate"] for r in raw["trace"] if r["kind"] == "assistant"][-1]
    assert [a["name"] for a in gate["denied_actions"]] == [retail.PRODUCT_TOOL]
    domain = retail._registry("without_product_details", "proposer_only").domain("retail")
    env = domain.create(retail._select(retail.DEFAULT_SUITE, tasks)[1])
    with pytest.raises(RuntimeError, match="Unadvertised"):
        env.invoke(Action(retail.PRODUCT_TOOL, {"product_id": "unreachable"}, "test"))
    with pytest.raises(FileExistsError):
        run(masked, tasks)


def test_role_delegation_is_reproducible_and_replayed(runtime, tmp_path):
    tasks = ["side_question", "feasible_exchange"]
    docs = []
    for i, role in enumerate(("proposer_only", "proposer_with_controller", "proposer_with_controller")):
        out = tmp_path / str(i)
        run(out, tasks, role=role)
        doc = read_json(out / retail.SUMMARY)
        docs.append(doc)
        verified = retail._process({"operation": "verify", "suite_path": str(retail.DEFAULT_SUITE), "output": str(out)})
        assert verified == {"metrics": doc["metrics"], "semantic_sha256": doc["semantic_sha256"]}
    assert docs[0]["metrics"]["controller_events"] == 0 < docs[1]["metrics"]["controller_events"]
    assert docs[0]["offered_tools"] == docs[1]["offered_tools"]
    assert docs[0]["metrics"]["terminal_decided_tasks"] == docs[1]["metrics"]["terminal_decided_tasks"] == 2
    assert docs[0]["semantic_sha256"] != docs[1]["semantic_sha256"] == docs[2]["semantic_sha256"]


def test_replay_rejects_resealed_state_tampering(runtime, tmp_path):
    run(tmp_path, ["side_question"])
    row, = episodes(tmp_path)
    row["episode"]["final_state"]["orders"].clear()
    path = tmp_path / retail.RAW
    path.write_bytes(gzip.compress((json.dumps(row) + "\n").encode(), mtime=0))
    info = tmp_path / retail.SUMMARY
    doc = read_json(info)
    doc["raw_sha256"] = sha256(path)
    info.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Final state drift"):
        retail._process({"operation": "verify", "suite_path": str(retail.DEFAULT_SUITE), "output": str(tmp_path)})
