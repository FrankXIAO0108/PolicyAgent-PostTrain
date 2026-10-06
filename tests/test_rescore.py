"""Offline verifier reassessment preserves and verifies its original evidence."""
from copy import deepcopy
import hashlib
import json
import subprocess
import sys

import pytest

from agent.runtime import action
from contracts.provenance import ROOT
from evaluation.regression import model_batch
from evaluation import rescore


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_changed(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def file_hashes(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob("*") if p.is_file()}


@pytest.fixture
def source(tmp_path):
    protocol = load(ROOT / "configs/aftersales_deepseek_protocol_v1.json")
    protocol["episodes"] = protocol["episodes"][:1]
    replies = iter([
        action("find_user_id_by_email", email="aftersales@example.test"),
        action("get_user_details", user_id="ext_user"),
        action("get_order_details", order_id="#EXT001"),
        action("return_delivered_order_items", order_id="#EXT001", item_ids=["ext_item_0"],
               payment_method_id="credit_card_ext"),
    ])
    path = tmp_path / "original"
    model_batch(protocol, {"model": "offline-rescore-fixture", "temperature": 0.0}, {}, path,
                proposer=lambda **kwargs: next(replies))
    return path


def test_new_verifier_decisions_use_original_expected_and_do_not_copy_or_change_raw(source, tmp_path, monkeypatch):
    before = file_hashes(source)
    expected = load(source / "manifest.json")["config"]["episodes"][0]["expected"]
    original = rescore.evaluate

    def new_verifier(raw, actual_expected):
        assert actual_expected == expected
        value = deepcopy(original(raw, actual_expected))
        value["predicates"].append({"predicate_id": "new_verifier_review", "verdict": "REVIEW",
                                    "capability_group": "evidence_consistency", "reason": "New coverage", "evidence": []})
        value["strict_pass"] = False
        return value

    monkeypatch.setattr(rescore, "evaluate", new_verifier)
    output = tmp_path / "reassessed"
    summary = rescore.rescore(source, output)
    assert summary["scope"] == "OFFLINE_VERIFIER_REASSESSMENT" and summary["new_model_calls"] == 0
    assert summary["source_inputs_sha256"][str(source / "0.episode.json")] == before["0.episode.json"]
    assert summary["source_inputs_sha256"][str(source / "lineage.json")] == before["lineage.json"]
    assert {"predicate_id": "new_verifier_review", "old": None, "new": "REVIEW"} in summary["results"][0]["changed_verdicts"]
    assert summary["results"][0]["old"]["predicates"] == load(source / "0.evaluation.json")["predicates"]
    evaluated = load(output / "0.evaluation.json")
    assert evaluated["cost_scope"] == "ORIGINAL_EPISODE" and evaluated["new_model_calls"] == 0
    assert not list(output.glob("*.episode.json"))
    assert file_hashes(source) == before
    assert load(output / "manifest.json")["sources_sha256"]


@pytest.mark.parametrize("change", ["raw", "evaluation", "summary_hash", "config", "identity", "sampling",
                                   "replay", "non_development", "totals", "final_holdout", "holdout_split", "test_split",
                                   "lineage_role", "lineage_tasks", "lineage_holdout", "lineage_split",
                                   "manifest_holdout", "nested_holdout", "split_conflict"])
def test_inconsistent_or_non_development_sources_fail_before_output_creation(source, tmp_path, change):
    if change in {"raw", "identity", "replay", "final_holdout", "holdout_split", "test_split"}:
        path = source / "0.episode.json"
        value = load(path)
        if change == "raw":
            value["messages"][0]["content"] += " changed"
        elif change == "identity":
            value["task_id"] = "extension:other"
        elif change == "replay":
            value["inference_mode"] = "RECORDED_REPLAY"
        elif change == "final_holdout":
            value["final_holdout"] = True
        else:
            value["source_split"] = "HOLDOUT" if change == "holdout_split" else "TEST"
    elif change.startswith("lineage_") or change == "split_conflict":
        path = source / "lineage.json"
        value = load(path)
        field, replacement = {
            "lineage_role": ("usage_role", "FINAL_EVALUATION"),
            "lineage_tasks": ("task_ids", ["extension:other"]),
            "lineage_holdout": ("final_holdout", True),
            "lineage_split": ("source_split", "TEST"),
            "split_conflict": ("source_split", "TRAIN"),
        }[change]
        value[field] = replacement
    elif change in {"config", "sampling", "non_development", "manifest_holdout", "nested_holdout"}:
        path = source / "manifest.json"
        value = load(path)
        if change == "config":
            value["config"]["episodes"][0]["expected"]["commits"] = 0
        elif change == "sampling":
            value["model_config"]["temperature"] = 0.5
        elif change == "non_development":
            value["config"]["scope"] = "FINAL_EVALUATION"
        elif change == "manifest_holdout":
            value["final_holdout"] = True
        else:
            value["info"] = {"source_data": {"final_holdout": True}}
    elif change == "evaluation":
        path = source / "0.evaluation.json"
        value = load(path)
        value["predicates"][0]["verdict"] = "FAIL"
    else:
        path = source / "summary.json"
        value = load(path)
        if change == "summary_hash":
            value["results"][0]["raw_episode_sha256"] = "wrong"
        else:
            value["terminal_successes"] = 999
    save_changed(path, value)
    before = file_hashes(source)
    output = tmp_path / "rejected"
    with pytest.raises(ValueError):
        rescore.rescore(source, output)
    assert not output.exists() and file_hashes(source) == before


def test_existing_output_and_original_directory_cannot_be_overwritten(source, tmp_path):
    output = tmp_path / "exists"
    output.mkdir()
    sentinel = output / "summary.json"
    sentinel.write_text("keep this", encoding="utf-8")
    before = file_hashes(source)
    for target in (output, source):
        with pytest.raises(FileExistsError):
            rescore.rescore(source, target)
    assert sentinel.read_text() == "keep this" and file_hashes(source) == before


def test_cli_reassessment_loads_no_agent_provider_or_tau2_runtime(source, tmp_path):
    script = '''
import importlib.abc, os, socket, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'agent','openai','litellm','dotenv'}:
            raise AssertionError('Unexpected runtime import: ' + fullname)
sys.meta_path.insert(0, Block())
original_getitem = os._Environ.__getitem__
def read_environment(environ, key):
    if key == 'DEEPSEEK_API_KEY':
        raise AssertionError('Credential access')
    return original_getitem(environ, key)
os._Environ.__getitem__ = read_environment
def no_network(*args, **kwargs):
    raise AssertionError('Network access')
socket.socket.connect = no_network
socket.create_connection = no_network
from evaluation.rescore import main
result = main(sys.argv[1:])
assert 'tau2' not in sys.modules
raise SystemExit(result)
'''
    output = tmp_path / "cli"
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", script, "--run-dir", str(source),
                             "--output-dir", str(output)], cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert load(output / "summary.json")["new_model_calls"] == 0
