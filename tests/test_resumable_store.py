"""Whole-task retry persistence and OS lock behavior; no model calls or training."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from contracts.provenance import digest
from evaluation.resumable_store import BatchStore, task_key


TASKS = [{"variant": "controlled", "task_id": "extension:one"},
         {"variant": "controlled", "task_id": "extension:two"}]
PROTOCOL = {"scope": "PROJECT_EXTENSION_DEVELOPMENT", "max_steps": 8,
            "episodes": [{"task_id": t["task_id"], "opening": "test"} for t in TASKS]}
BINDING = {"plan_sha256": "plan", "config_file_sha256": "config", "protocol_file_sha256": "protocol",
           "sources_sha256": {"source.py": "source"}, "project_commit": "project", "upstream_commit": "upstream",
           "model_config": {"model": "scripted", "temperature": 0.0, "seed": 300},
           "protocol": PROTOCOL, "variants": ["controlled"], "base_budget": {"max_calls": 10}}


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def artifacts(path, task, *, success=True):
    path.mkdir()
    task_id, variant = task["task_id"], task["variant"]
    config = PROTOCOL | {"episodes": [e for e in PROTOCOL["episodes"] if e["task_id"] == task_id]}
    manifest = {k: BINDING[k] for k in ("sources_sha256", "project_commit", "upstream_commit", "model_config")}
    manifest.update(task_ids=[task_id], variant=variant, config=config, config_sha256=digest(config))
    raw = {"task_id": task_id, "variant": variant, "model": "scripted", "sampling": {"temperature": 0.0, "seed": 300},
           "completion": {"stop_reason": "SCRIPTED_USER_STOP"}, "cost": {"tokens": 2}, "messages": []}
    save(path / "manifest.json", manifest)
    save(path / "0.episode.json", raw)
    evaluation = {"scope": "PROJECT_EXTENSION_DEVELOPMENT", "terminal_success": success, "strict_pass": success,
                  "termination": raw["completion"], "cost": raw["cost"], "predicates": [],
                  "raw_episode_sha256": hashlib.sha256((path / "0.episode.json").read_bytes()).hexdigest()}
    save(path / "0.evaluation.json", evaluation)
    row = {"task_id": task_id, **evaluation}
    save(path / "summary.json", {"scope": "PROJECT_EXTENSION_SCRIPTED_USER_MODEL_RUN", "variant": variant,
                                  "model": "scripted", "episodes": 1, "results": [row], "runtime_errors": 0,
                                  "terminal_successes": int(success), "strict_passes": int(success)})
    (path / "0.events.jsonl").write_text('{"step":1}\n', encoding="utf-8")
    (path / "badcases.sqlite3").write_bytes(b"not part of frozen JSON evidence")
    return row


def test_completed_task_is_hash_verified_and_skipped_on_resume(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    save(output / "plan.json", {"offline": True})
    key = task_key(**TASKS[0])
    with BatchStore(output, BINDING, TASKS) as store:
        attempt = store.start(key)
        assert not attempt.exists()
        assert attempt == output / "tasks/0/attempt-0001"
        expected = artifacts(attempt, TASKS[0])
        assert store.complete(key, attempt) == expected
        with pytest.raises(ValueError, match="pending"):
            store.start(key)
    with BatchStore(output, BINDING, TASKS, resume=True) as store:
        assert [t["key"] for t in store.pending_tasks()] == [task_key(**TASKS[1])]
        snapshot = store.snapshot()
        assert snapshot["completed_tasks"] == 1
        assert snapshot["tasks"][0]["result"] == expected
        assert "0.events.jsonl" in snapshot["tasks"][0]["attempts"][0]["hashes"]
        assert "badcases.sqlite3" not in snapshot["tasks"][0]["attempts"][0]["hashes"]


def test_completed_business_failure_is_not_silently_retried(tmp_path):
    with BatchStore(tmp_path / "run", BINDING, TASKS) as store:
        key = task_key(**TASKS[0])
        attempt = store.start(key)
        artifacts(attempt, TASKS[0], success=False)
        store.complete(key, attempt)
        assert key not in [t["key"] for t in store.pending_tasks()]
        assert store.snapshot()["tasks"][0]["result"]["strict_pass"] is False


@pytest.mark.parametrize("name", ["0.episode.json", "0.events.jsonl", "extra.json"])
def test_completed_json_or_events_tampering_prevents_skip(tmp_path, name):
    output = tmp_path / "run"
    with BatchStore(output, BINDING, TASKS) as store:
        key = task_key(**TASKS[0])
        attempt = store.start(key)
        artifacts(attempt, TASKS[0])
        store.complete(key, attempt)
    (attempt / name).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        with BatchStore(output, BINDING, TASKS, resume=True):
            pass
    with pytest.raises(ValueError, match="hash mismatch"):
        BatchStore.read_snapshot(output)


@pytest.mark.parametrize("field", ["config_file_sha256", "sources_sha256", "model_config", "base_budget"])
def test_resume_binding_drift_is_rejected(tmp_path, field):
    output = tmp_path / "run"
    with BatchStore(output, BINDING, TASKS):
        pass
    changed = deepcopy(BINDING)
    changed[field] = "changed"
    with pytest.raises(ValueError, match="binding"):
        with BatchStore(output, changed, TASKS, resume=True):
            pass


def test_task_order_and_resume_code_drift_are_rejected(tmp_path):
    output = tmp_path / "run"
    with BatchStore(output, BINDING, TASKS):
        pass
    with pytest.raises(ValueError, match="task order"):
        with BatchStore(output, BINDING, list(reversed(TASKS)), resume=True):
            pass
    with sqlite3.connect(output / "batch.sqlite") as db:
        db.execute("UPDATE run SET store_sha256='old-code'")
    with pytest.raises(ValueError, match="resume code"):
        with BatchStore(output, BINDING, TASKS, resume=True):
            pass


@pytest.mark.parametrize("mutation", ["raw_hash", "identity", "summary", "missing"])
def test_complete_requires_consistent_single_task_artifacts(tmp_path, mutation):
    with BatchStore(tmp_path / "run", BINDING, TASKS) as store:
        key = task_key(**TASKS[0])
        attempt = store.start(key)
        artifacts(attempt, TASKS[0])
        if mutation == "raw_hash":
            (attempt / "0.episode.json").write_text((attempt / "0.episode.json").read_text() + "\n")
        elif mutation == "identity":
            raw = json.loads((attempt / "0.episode.json").read_text())
            raw["task_id"] = "extension:wrong"
            save(attempt / "0.episode.json", raw)
        elif mutation == "summary":
            summary = json.loads((attempt / "summary.json").read_text())
            summary["strict_passes"] = 0
            save(attempt / "summary.json", summary)
        else:
            (attempt / "0.evaluation.json").unlink()
        with pytest.raises(ValueError):
            store.complete(key, attempt)
        assert store.snapshot()["tasks"][0]["status"] == "RUNNING"


def test_read_snapshot_does_not_interrupt_a_live_writer(tmp_path):
    output = tmp_path / "run"
    with BatchStore(output, BINDING, TASKS) as store:
        store.start(task_key(**TASKS[0]))
        state = BatchStore.read_snapshot(output)
        assert state["tasks"][0]["status"] == "RUNNING"
        assert state["status_observation"] == "RECORDED_ONLY_PROCESS_LIVENESS_NOT_CHECKED"
        assert store.snapshot()["tasks"][0]["status"] == "RUNNING"


def test_process_death_releases_lock_and_retries_only_in_a_new_attempt(tmp_path):
    output = tmp_path / "run"
    script = '''
import json, sys, time
from pathlib import Path
from evaluation.resumable_store import BatchStore, task_key
tasks=json.loads(sys.argv[2]); binding=json.loads(sys.argv[3])
with BatchStore(sys.argv[1],binding,tasks) as store:
    p=store.start(task_key(**tasks[0]));p.mkdir()
    (p/'partial.json').write_text('{"unfinished":true}')
    print('READY',flush=True)
    time.sleep(60)
'''
    process = subprocess.Popen([sys.executable, "-u", "-c", script, str(output), json.dumps(TASKS), json.dumps(BINDING)],
                               cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    try:
        assert process.stdout.readline().strip() == "READY"
        with pytest.raises(RuntimeError, match="Another runner"):
            with BatchStore(output, BINDING, TASKS, resume=True):
                pass
        process.kill()
        process.wait(timeout=10)
        recorded = BatchStore.read_snapshot(output)
        assert recorded["tasks"][0]["status"] == "RUNNING"  # Read-only status does not guess liveness.
        with BatchStore(output, BINDING, TASKS, resume=True) as store:
            task = store.snapshot()["tasks"][0]
            assert task["status"] == task["attempts"][0]["status"] == "INTERRUPTED"
            next_path = store.start(task_key(**TASKS[0]))
            assert next_path.name == "attempt-0002" and not next_path.exists()
            assert (output / "tasks/0/attempt-0001/partial.json").is_file()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        process.stdout.close()
        process.stderr.close()


def test_fresh_run_never_overwrites_old_state(tmp_path):
    output = tmp_path / "run"
    with BatchStore(output, BINDING, TASKS):
        pass
    with pytest.raises(FileExistsError):
        with BatchStore(output, BINDING, TASKS):
            pass


def test_cached_completed_result_cannot_replace_frozen_evaluation(tmp_path):
    output = tmp_path / "run"
    with BatchStore(output, BINDING, TASKS) as store:
        key = task_key(**TASKS[0])
        attempt = store.start(key)
        result = artifacts(attempt, TASKS[0], success=False)
        store.complete(key, attempt)
    result["strict_pass"] = True
    with sqlite3.connect(output / "batch.sqlite") as db:
        db.execute("UPDATE attempts SET result=? WHERE status='COMPLETED'", (json.dumps(result),))
    with pytest.raises(ValueError, match="result cache"):
        BatchStore.read_snapshot(output)


def test_attempt_binding_can_be_a_frozen_subset_of_full_api_run_binding(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    save(output / "run.json", {"binding": "immutable metadata"})
    binding = deepcopy(BINDING)
    binding["attempt_sources_sha256"] = binding["sources_sha256"]
    binding["attempt_model_config"] = binding["model_config"]
    binding["sources_sha256"] = {"full_upstream.py": "hash", **binding["sources_sha256"]}
    binding["model_config"] = {"budget_usd": 1, **binding["model_config"]}
    with BatchStore(output, binding, TASKS) as store:
        key = task_key(**TASKS[0])
        attempt = store.start(key)
        artifacts(attempt, TASKS[0])
        store.complete(key, attempt)
        assert store.snapshot()["completed_tasks"] == 1


def test_real_single_task_model_batch_artifacts_are_accepted(tmp_path):
    from tau2.data_model.message import AssistantMessage
    from evaluation.regression import model_batch
    task = {"variant": "controlled", "task_id": "extension:real-store-integration"}
    protocol = {"scope": "PROJECT_EXTENSION_DEVELOPMENT", "max_steps": 8, "max_same_read": 3,
                "episodes": [{"task_id": task["task_id"], "opening": "I need help.",
                              "expected": {"order": {"status": "delivered"}, "commits": 0}}]}
    model_config = {"model": "scripted"}
    with BatchStore(tmp_path / "real", {"protocol": protocol, "model_config": model_config}, [task]) as store:
        key = task_key(**task)
        attempt = store.start(key)
        result = model_batch(protocol, model_config, {}, attempt, variant=task["variant"],
                             proposer=lambda **kw: AssistantMessage.text("Which order and items would you like to return?"))
        assert store.complete(key, attempt) == json.loads(json.dumps(result["results"][0]))
        assert store.pending_tasks() == []


@pytest.mark.parametrize("mutation", ["delete_pending", "fake_completed", "identity", "metadata_tasks", "metadata_binding"])
def test_corrupt_task_matrix_cannot_shrink_denominator_or_invent_completion(tmp_path, mutation):
    output = tmp_path / "run"
    with BatchStore(output, BINDING, TASKS):
        pass
    with sqlite3.connect(output / "batch.sqlite") as db:
        if mutation == "delete_pending":
            db.execute("DELETE FROM tasks WHERE ordinal=1")
        elif mutation == "fake_completed":
            db.execute("UPDATE tasks SET status='COMPLETED' WHERE ordinal=0")
        elif mutation == "identity":
            db.execute("UPDATE tasks SET task_id='extension:wrong' WHERE ordinal=1")
        elif mutation == "metadata_tasks":
            frozen = json.loads(db.execute("SELECT tasks FROM run").fetchone()[0])
            db.execute("UPDATE run SET tasks=?", (json.dumps(frozen[:1]),))
        else:
            db.execute("UPDATE run SET binding='{}'")
    with pytest.raises(ValueError):
        BatchStore.read_snapshot(output)
    with pytest.raises(ValueError):
        with BatchStore(output, BINDING, TASKS, resume=True):
            pass


def test_deleting_unfinished_task_after_real_completion_never_reports_finished_batch(tmp_path):
    output = tmp_path / "run"
    with BatchStore(output, BINDING, TASKS) as store:
        key = task_key(**TASKS[0])
        path = store.start(key)
        artifacts(path, TASKS[0])
        store.complete(key, path)
    with sqlite3.connect(output / "batch.sqlite") as db:
        db.execute("DELETE FROM tasks WHERE ordinal=1")
    with pytest.raises(ValueError, match="count"):
        BatchStore.read_snapshot(output)


@pytest.mark.parametrize("mutation", ["ordinal_gap", "path", "completed_attempt_only", "running_without_active"])
def test_task_and_attempt_states_must_agree(tmp_path, mutation):
    output = tmp_path / "run"
    with BatchStore(output, BINDING, TASKS) as store:
        store.start(task_key(**TASKS[0]))
    with sqlite3.connect(output / "batch.sqlite") as db:
        if mutation == "ordinal_gap":
            db.execute("UPDATE attempts SET ordinal=3")
        elif mutation == "path":
            db.execute("UPDATE attempts SET path='../outside'")
        elif mutation == "completed_attempt_only":
            db.execute("UPDATE attempts SET status='COMPLETED'")
        else:
            db.execute("UPDATE tasks SET status='RUNNING' WHERE ordinal=0")
    with pytest.raises(ValueError):
        BatchStore.read_snapshot(output)


def test_explicit_interrupt_is_visible_before_context_exit_and_preserves_attempt(tmp_path):
    with BatchStore(tmp_path / "run", BINDING, TASKS) as store:
        key = task_key(**TASKS[0])
        old = store.start(key)
        old.mkdir()
        (old / "partial.json").write_text("{}")
        store.interrupt(key, "BUDGET_PAUSED")
        state = store.snapshot()["tasks"][0]
        assert state["status"] == "INTERRUPTED" and state["attempts"][0]["reason"] == "BUDGET_PAUSED"
        new = store.start(key)
        assert new.name == "attempt-0002" and (old / "partial.json").read_text() == "{}"
        with pytest.raises(ValueError, match="fixed code"):
            store.interrupt(key, "arbitrary exception text must not be saved")
