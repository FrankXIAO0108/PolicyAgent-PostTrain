"""Dependency boundaries are enforced in fresh interpreters, not sys.modules caches."""
import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def isolated(code, forbidden):
    bootstrap = f'''
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == p or fullname.startswith(p + ".") for p in {forbidden!r}):
            raise AssertionError("Forbidden dependency: " + fullname)
sys.meta_path.insert(0, Block())
'''
    result = subprocess.run([sys.executable, "-c", bootstrap + code], cwd=ROOT,
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_agent_executes_without_training_or_evaluation(tmp_path):
    isolated(f'''
from pathlib import Path
from agent.cli import main
main(["demo", "--output-dir", {str(tmp_path / 'demo')!r}])
''', ["posttrain", "evaluation", "src.training", "src.rl", "src.evaluation", "src.harness"])
    summary = json.loads((tmp_path / "demo/summary.json").read_text())
    assert summary["order_status"] == "return requested"
    assert summary["external_model_calls"] == 0


def test_evaluation_batch_does_not_load_training(tmp_path):
    isolated(f'''
from pathlib import Path
from evaluation.batch import batch
batch(Path("configs/aftersales_extension_v1.json"), Path({str(tmp_path / 'batch')!r}))
''', ["posttrain", "src.training", "src.rl"])
    output = tmp_path / "batch"
    summary = json.loads((output / "summary.json").read_text())
    assert not summary["exports"]
    assert not list(output.glob("*.candidate.json"))


def test_shared_contracts_do_not_load_any_business_package():
    isolated('''
from contracts import episode, json_io, model, provenance
assert json_io.canonical_json_sha256({"x": 1})
''', ["agent", "evaluation", "posttrain", "src", "tau2"])


@pytest.mark.parametrize(("old", "new"), [
    ("src.agents.stateful_retail_agent", "agent.stateful"),
    ("src.agents.aftersales_agent", "agent.aftersales"),
    ("src.agents.retail_write_contract", "agent.write_contract"),
    ("src.harness.aftersales_runtime", "agent.runtime"),
    ("src.harness.aftersales_evaluation", "evaluation.aftersales"),
    ("src.harness.aftersales_suite", "evaluation.scenarios"),
    ("src.harness.aftersales_regression", "evaluation.regression"),
    ("src.harness.contracts", "contracts.episode"),
    ("src.harness.evidence_adapter", "evaluation.evidence_adapter"),
    ("src.harness.lineage_verification", "evaluation.lineage"),
])
def test_legacy_alias_is_same_module(old, new):
    assert importlib.import_module(old) is importlib.import_module(new)


def test_model_contract_is_same_through_legacy_facade():
    from contracts.model import inspect_checkpoint
    from src.harness.aftersales_data import inspect_checkpoint as legacy
    assert legacy is inspect_checkpoint


def test_agent_snapshot_hash_scope_excludes_training():
    from contracts.provenance import provenance
    paths = provenance({}, scope="agent")["sources_sha256"]
    assert any("agent" in Path(p).parts for p in paths)
    assert not any("training" in Path(p).parts or "posttrain" in Path(p).parts for p in paths)


def test_runtime_source_hashes_include_new_packages():
    from contracts.provenance import provenance
    paths = provenance({})["sources_sha256"]
    for package in ("agent", "evaluation", "posttrain", "contracts"):
        assert any(Path(p).is_relative_to(ROOT / package) for p in paths)


def test_sft_grpo_delegation_preserves_existing_trainer(monkeypatch):
    from posttrain import sft, grpo
    old_sft = importlib.import_module("src.training.run_teacher_sft")
    old_grpo = importlib.import_module("src.training.run_retail_agentic_grpo")
    monkeypatch.setattr(old_sft, "main", lambda: "sft-dispatched")
    monkeypatch.setattr(old_grpo, "main", lambda: "grpo-dispatched")
    assert sft.main() == "sft-dispatched"
    assert grpo.main() == "grpo-dispatched"


def test_legacy_batch_keeps_candidate_export(monkeypatch, tmp_path):
    from src.harness import aftersales_cli as legacy
    import evaluation.batch
    calls = []
    monkeypatch.setattr(evaluation.batch, "batch", lambda *a, **kw: calls.append(kw) or {})
    legacy.batch(ROOT / "configs/aftersales_extension_v1.json", tmp_path)
    assert callable(calls[0]["candidate_exporter"])
