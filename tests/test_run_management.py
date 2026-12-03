import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from contracts.provenance import ROOT
from research_infra.__main__ import main
from research_infra.analysis import compare
from research_infra.checkpoints import checkpoint_inventory
from research_infra.resources import ResourceMonitor
from research_infra.tracker import Run, history, read_json, read_run, save_json


def record(root, variant):
    spec = {"study": "catalog-smoke", "kind": "prompt", "variant": variant, "hypothesis": "smoke", "seed": 1,
            "factors": ["prompt"], "settings": {"model": "toy", "dataset": "synthetic", "prompt": variant,
            "reward": "binary", "training": "none", "evaluation": "count", "sampling": "fixed", "environment": "toy",
            "tools": [], "task_ids": ["one"], "resources": {"compute_usd_per_wall_hour": 1.5}}}
    with Run(root, spec, command=["smoke"]) as run:
        save_json(run.path / "sample.json", [1])
        run.finish({"count": 1}, ["sample.json"], cost_usd=0)
    return run


def test_recursive_history_filters_duplicates_and_global_compare(tmp_path, capsys):
    a = record(tmp_path / "project/a/runs", "a")
    b = record(tmp_path / "project/deep/b/runs", "b")
    old = tmp_path / "legacy"
    old.mkdir()
    save_json(old / "manifest.json", {"experiment": "historical input"})
    copy = shutil.copytree(a.path, tmp_path / "copy" / a.run_id)
    assert len(history(tmp_path)) == 2
    assert not history(tmp_path, kind="tool")
    assert main(["history", "--root", str(tmp_path), "--kind", "prompt", "--run-id", b.run_id, "--summary"]) == 0
    row, = json.loads(capsys.readouterr().out)
    assert row["path"] == b.path.relative_to(tmp_path).as_posix()
    report = compare(tmp_path, [a.run_id, b.run_id])
    assert all(r["values"]["run.process_cpu_seconds"] >= 0 for r in report["runs"])
    (copy / "result.json").unlink()
    with pytest.raises(ValueError, match="Conflicting"):
        history(tmp_path)


def test_resource_scope_failure_and_legacy_absence(tmp_path):
    a = record(tmp_path / "runs", "a")
    saved = read_run(a.path)["result"]
    obs = saved["resources"]
    assert obs["wall_seconds"] == saved["runtime_seconds"]
    assert saved["cost_usd"] == 0 and obs["estimated_compute_cost_usd"] == saved["runtime_seconds"] * 1.5 / 3600
    assert obs["sample_mode"] == "periodic_and_endpoints" and obs["samples"] >= 2
    if obs["memory_backend"]:
        assert obs["tree_rss_sampled_peak_bytes"] > 0 and obs["rss_samples"] > 0
    assert obs["gpu_utilization"] is None
    with pytest.raises(LookupError):
        with Run(tmp_path / "runs", read_run(a.path)["manifest"]["config"], command=["test"]) as failed:
            raise LookupError
    assert read_run(failed.path)["result"]["resources"]["process_cpu_seconds"] >= 0
    endpoint = ResourceMonitor().finish(0.5)
    assert endpoint["sample_mode"] == "endpoints" and endpoint["estimated_compute_cost_usd"] is None
    frozen = ROOT / "experiments/20261130_research_infra_v1/scalar/runs/cb0de9a99ddc438f98e5aacffe26cc74"
    assert read_run(frozen)["result"].get("resources") is None


def test_checkpoints_resolve_existing_external_weights_and_paired_critic():
    root = ROOT / "experiments"
    scalar = checkpoint_inventory(root, run_id="cb0de9a99ddc438f98e5aacffe26cc74")[0]
    assert scalar["kind"] == "none" and not scalar["can_resume_training"]
    frozen = checkpoint_inventory(root, run_id="398a2fbdf02e45558a09e8abcb395057")[0]
    assert frozen["kind"] == "referenced_weights" and frozen["can_reload_weights"]
    assert not frozen["optimizer_state"] and not frozen["rng_state"]
    checkpoint = checkpoint_inventory(root, run_id="322e949f65d74be2b99cf79842d07af2")[0]
    assert checkpoint["kind"] == "saved_weights" and checkpoint["critic"] and not checkpoint["can_resume_training"]
    assert len(checkpoint["critic_file_sha256"]) == 64


def test_cuda_sampler_only_observes_an_initialized_allocator(monkeypatch):
    active = False
    readings = {"allocated": 100, "reserved": 200}
    def count():
        assert active, "monitor must not initialize CUDA"
        return 1
    cuda = SimpleNamespace(is_initialized=lambda: active, device_count=count,
                           memory_allocated=lambda _device: readings["allocated"],
                           memory_reserved=lambda _device: readings["reserved"])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    assert ResourceMonitor().finish(.1)["cuda_sampled_peaks"] is None
    active = True
    mon = ResourceMonitor()
    readings.update(allocated=150, reserved=180)
    assert mon.finish(.1)["cuda_sampled_peaks"] == {"0": {"allocated_bytes": 150, "reserved_bytes": 200}}


def test_uniform_checkpoint_entry_proves_native_resume(tmp_path, capsys):
    mini = ROOT / "mini-agent-rl"
    cfg = mini / "configs/toy.json"
    prefix, full, resumed = (tmp_path / p for p in ("first", "full", "resumed"))
    cmd = [sys.executable, "-m", "mini_agent_rl", "demo", "--config", str(cfg)]
    for path, extra in ((prefix, ["--stop-after", "1"]), (full, [])):
        subprocess.run([*cmd, "--output", str(path), *extra], cwd=mini, capture_output=True, check=True)
    checkpoint = Path(read_json(prefix / "summary.json")["checkpoint"])
    options = ["--checkpoint", str(checkpoint), "--config", str(cfg)]
    assert main(["inspect-checkpoint", *options]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["completed_updates"] == 1 and info["can_resume_training"] and info["rng_state"] and info["has_learner_state"]
    assert main(["resume", *options, "--output", str(resumed)]) == 0
    saved = json.loads(capsys.readouterr().out)["resumed"]
    assert saved["policy_sha256"] == read_json(full / "summary.json")["policy_sha256"]
    assert saved["new_updates"] == saved["completed_updates"] - 1
    with pytest.raises(FileExistsError):
        main(["resume", *options, "--output", str(resumed)])
    from contracts.provenance import digest
    broken = tmp_path / "incomplete.json"
    envelope = read_json(checkpoint)
    del envelope["payload"]["rng_state"]
    envelope["sha256"] = digest(envelope["payload"])
    save_json(broken, envelope)
    other = tmp_path / "should-not-start"
    for cmd in (["inspect-checkpoint"], ["resume", "--output", str(other)]):
        with pytest.raises(ValueError, match="invalid RNG state"):
            main([*cmd, "--checkpoint", str(broken), "--config", str(cfg)])
    assert not other.exists()
