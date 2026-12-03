import pytest

from contracts.provenance import ROOT
from research_infra.retail_study import DEFAULT_CONFIG, _bound_suite, _read_protocol, main, verify_retail_studies
from research_infra.tracker import read_json, save_json


SUITE = ROOT / "benchmark_release/modular_data/tasks.v2.json"


@pytest.mark.parametrize(("change", "message"), [
    ({"task_ids": ["feasible_exchange", "side_question"]}, "source order"),
    ({"task_ids": ["side_question", "side_question"]}, "distinct"),
    ({"suite_sha256": "e" * 64}, "hash mismatch"),
    ({"role_levels": ["all", "proposer_only"]}, "contrasts"),
    ({"seed": 3}, "deterministic"),
])
def test_invalid_protocol_rejected_before_creating_output(tmp_path, change, message):
    cfg = tmp_path / "cfg.json"
    save_json(cfg, {**read_json(DEFAULT_CONFIG), **change})
    with pytest.raises(ValueError, match=message):
        main(["--config", str(cfg), "--suite", str(SUITE), "--output", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_frozen_protocol_lists_all_twenty_dev_fixtures():
    cfg, _, _ = _read_protocol(DEFAULT_CONFIG, SUITE)
    assert cfg["task_ids"] == [t["id"] for t in read_json(SUITE) if t["domain"] == "retail" and t["split"] == "dev"]
    assert len(cfg["task_ids"]) == 20


def test_git_line_endings_restore_only_exact_frozen_input(tmp_path):
    cfg = read_json(DEFAULT_CONFIG)
    lf = tmp_path / "portable.json"
    lf.write_bytes(SUITE.read_bytes().replace(b"\r\n", b"\n"))
    with _bound_suite(lf, cfg["suite_sha256"]) as bound:
        from hashlib import sha256
        assert sha256(bound.read_bytes()).hexdigest() == cfg["suite_sha256"]
    lf.write_bytes(lf.read_bytes() + b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        with _bound_suite(lf, cfg["suite_sha256"]):
            pass


def test_four_real_conditions_share_baseline(tmp_path):
    pytest.importorskip("tau2")
    cfg, output = tmp_path / "cfg.json", tmp_path / "study"
    save_json(cfg, {**read_json(DEFAULT_CONFIG), "task_ids": ["request_not_refund", "feasible_exchange"]})
    assert main(["--config", str(cfg), "--suite", str(SUITE), "--output", str(output)]) == 0
    verified = verify_retail_studies(output, suite_path=SUITE)
    assert verified["conditions"]["tool/all"] == verified["conditions"]["agent_role/proposer_only"]
    assert verified["conditions"]["tool/without_product_details"] != verified["common_baseline_semantic_sha256"]
    tool = read_json(output / "tool/report/comparison.json")
    vals = {r["variant"]: r["values"] for r in tool["runs"]}
    assert vals["all"]["task_count"] == vals["without_product_details"]["task_count"] == 2
    assert vals["all"]["terminal_pass_tasks"] == 2 and vals["without_product_details"]["terminal_pass_tasks"] == 1
    assert vals["all"]["unavailable_tool_requests"] == 0 and vals["without_product_details"]["unavailable_tool_requests"] == 1
    with pytest.raises(FileExistsError):
        main(["--config", str(cfg), "--suite", str(SUITE), "--output", str(output)])
