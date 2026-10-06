"""Durable whole-task attempts with an OS-owned writer lock; never session resume."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def task_key(variant, task_id):
    return _json([variant, task_id])


class BatchStore:
    """A single process owns this context and starts each retry in a fresh environment."""

    def __init__(self, output, binding, tasks, *, resume=False):
        self.output = Path(output).resolve()
        self.binding = json.loads(_json(binding))
        self.tasks = [{"key": task_key(t["variant"], t["task_id"]), "index": i,
                       "variant": t["variant"], "task_id": t["task_id"]} for i, t in enumerate(tasks)]
        if (not self.tasks or len({t["key"] for t in self.tasks}) != len(self.tasks) or
                any(t["variant"] not in {"baseline", "controlled"} or not t["task_id"].startswith("extension:") for t in self.tasks)):
            raise ValueError("Unique extension task/variant identities are required")
        self.resume = resume
        self.db = self.lock = None

    @classmethod
    def read_snapshot(cls, output):
        """Read recorded state without taking ownership or guessing writer liveness."""
        output = Path(output).resolve()
        database = output / "batch.sqlite"
        if not database.is_file():
            raise ValueError("Batch state is absent")
        db = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN")  # One consistent read snapshot while a separate writer is active.
            if db.execute("PRAGMA user_version").fetchone()[0] != 2:
                raise ValueError("Unsupported batch state schema")
            run = db.execute("SELECT * FROM run WHERE id=1").fetchone()
            if run is None:
                raise ValueError("Batch identity is absent")
            store = cls(output, json.loads(run["binding"]), json.loads(run["tasks"]), resume=True)
            store.db = db
            result = store.snapshot()
            result["status_observation"] = "RECORDED_ONLY_PROCESS_LIVENESS_NOT_CHECKED"
            return result
        finally:
            db.close()

    def __enter__(self):
        if self.resume and not self.output.is_dir():
            raise ValueError("Cannot resume an absent batch")
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = (self.output / ".batch.lock").open("a+b")
        try:
            self.lock.seek(0, os.SEEK_END)
            if self.lock.tell() == 0:
                self.lock.write(b"0")
                self.lock.flush()
            self.lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("Another runner owns this batch directory") from exc
            database = self.output / "batch.sqlite"
            if self.resume:
                if not database.is_file():
                    raise ValueError("Batch state is absent; cannot resume")
            else:
                allowed = {".batch.lock", "plan.json", "manifest.json", "run.json"}
                if any(p.name not in allowed or not p.is_file() for p in self.output.iterdir()):
                    raise FileExistsError("Fresh batch directory contains prior state or artifacts")
            self.db = sqlite3.connect(database, timeout=0, isolation_level=None)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA synchronous=FULL")
            code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            if not self.resume:
                self.db.executescript("""
                    CREATE TABLE run (id INTEGER PRIMARY KEY CHECK(id=1), binding TEXT NOT NULL,
                        tasks TEXT NOT NULL, store_sha256 TEXT NOT NULL, created_at TEXT NOT NULL,
                        identity_sha256 TEXT NOT NULL);
                    CREATE TABLE tasks (key TEXT PRIMARY KEY, ordinal INTEGER UNIQUE NOT NULL,
                        variant TEXT NOT NULL, task_id TEXT NOT NULL, status TEXT NOT NULL);
                    CREATE TABLE attempts (task_key TEXT NOT NULL REFERENCES tasks(key), ordinal INTEGER NOT NULL,
                        path TEXT UNIQUE NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL,
                        finished_at TEXT, reason TEXT, hashes TEXT, result TEXT,
                        PRIMARY KEY(task_key,ordinal));
                    PRAGMA user_version=2;
                """)
                with self._transaction():
                    identity = {"binding": self.binding, "tasks": self.tasks, "store_sha256": code_hash}
                    self.db.execute("INSERT INTO run VALUES(1,?,?,?,?,?)",
                                    (_json(self.binding), _json(self.tasks), code_hash, _now(), _hash(identity)))
                    self.db.executemany("INSERT INTO tasks VALUES(?,?,?,?,?)",
                                        [(t["key"], t["index"], t["variant"], t["task_id"], "PENDING") for t in self.tasks])
            else:
                if self.db.execute("PRAGMA user_version").fetchone()[0] != 2:
                    raise ValueError("Unsupported batch state schema")
                run = self.db.execute("SELECT * FROM run WHERE id=1").fetchone()
                if not run or (run["binding"], run["tasks"], run["store_sha256"]) != (_json(self.binding), _json(self.tasks), code_hash):
                    raise ValueError("Resume rejected: run binding, task order, or resume code changed")
                self._validate_state()
                self._verify_completed()
                with self._transaction():
                    self.db.execute("UPDATE attempts SET status='INTERRUPTED',finished_at=?,reason=? WHERE status='RUNNING'",
                                    (_now(), "Previous writer exited before atomic completion"))
                    self.db.execute("UPDATE tasks SET status='INTERRUPTED' WHERE status='RUNNING'")
            self._validate_state()
            return self
        except BaseException:
            self._close()
            raise

    @contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        if self.lock is not None:
            # Closing a file descriptor releases its OS lock, including after process death.
            self.lock.close()
            self.lock = None

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self.db is not None:
                with self._transaction():
                    self.db.execute("UPDATE attempts SET status='INTERRUPTED',finished_at=?,reason=? WHERE status='RUNNING'",
                                    (_now(), "Writer context exited before atomic completion"))
                    self.db.execute("UPDATE tasks SET status='INTERRUPTED' WHERE status='RUNNING'")
        finally:
            self._close()

    def _task(self, key):
        row = self.db.execute("SELECT * FROM tasks WHERE key=?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return row

    def _validate_state(self):
        runs = self.db.execute("SELECT * FROM run").fetchall()
        if len(runs) != 1 or runs[0]["id"] != 1:
            raise ValueError("Batch metadata identity is absent or duplicated")
        run = runs[0]
        binding, frozen = json.loads(run["binding"]), json.loads(run["tasks"])
        identity = {"binding": binding, "tasks": frozen, "store_sha256": run["store_sha256"]}
        if _hash(identity) != run["identity_sha256"] or binding != self.binding or frozen != self.tasks:
            raise ValueError("Batch metadata identity hash or frozen task binding differs")
        if "protocol" in binding and "variants" in binding:
            expected = [{"key": task_key(variant, episode["task_id"]), "index": index,
                         "variant": variant, "task_id": episode["task_id"]}
                        for index, (variant, episode) in enumerate(
                            (variant, episode) for variant in binding["variants"] for episode in binding["protocol"]["episodes"])]
            if frozen != expected:
                raise ValueError("Frozen tasks differ from the bound protocol/variant matrix")
        outer_path = self.output / "run.json"
        if outer_path.is_file():
            outer = json.loads(outer_path.read_bytes())
            if outer.get("schema_version") == "resumable-api-run-v1" and (
                    outer.get("binding") != binding or outer.get("binding_sha256") != _hash(binding)):
                raise ValueError("Batch metadata differs from the outer run identity")
        rows = self.db.execute("SELECT * FROM tasks ORDER BY ordinal").fetchall()
        actual = [{"key": t["key"], "index": t["ordinal"], "variant": t["variant"], "task_id": t["task_id"]} for t in rows]
        if actual != frozen:
            raise ValueError("Persistent task identities/count/order differ from frozen tasks")
        attempts = self.db.execute("SELECT * FROM attempts ORDER BY task_key,ordinal").fetchall()
        if any(a["task_key"] not in {t["key"] for t in rows} for a in attempts):
            raise ValueError("Attempt has no bound task")
        for task in rows:
            history = [a for a in attempts if a["task_key"] == task["key"]]
            if [a["ordinal"] for a in history] != list(range(1, len(history) + 1)):
                raise ValueError("Attempt ordinals must be continuous")
            for a in history:
                expected_path = f"tasks/{task['ordinal']}/attempt-{a['ordinal']:04d}"
                if a["path"] != expected_path or a["status"] not in {"RUNNING", "INTERRUPTED", "COMPLETED"}:
                    raise ValueError("Attempt identity/path/status is invalid")
                self._path(a["path"])
                if not a["started_at"] or (a["status"] == "RUNNING") != (a["finished_at"] is None):
                    raise ValueError("Attempt timestamps conflict with its recorded state")
                if a["status"] == "COMPLETED":
                    if not a["hashes"] or not a["result"] or not isinstance(json.loads(a["result"]), dict):
                        raise ValueError("Completed attempt lacks frozen evidence or result")
                elif a["hashes"] is not None or a["result"] is not None:
                    raise ValueError("Uncompleted attempt carries a completed result")
            states = [a["status"] for a in history]
            valid = {
                "PENDING": not states,
                "RUNNING": bool(states) and states[-1] == "RUNNING" and all(s == "INTERRUPTED" for s in states[:-1]),
                "INTERRUPTED": bool(states) and all(s == "INTERRUPTED" for s in states),
                "COMPLETED": bool(states) and states[-1] == "COMPLETED" and all(s == "INTERRUPTED" for s in states[:-1]),
            }
            if not valid.get(task["status"], False):
                raise ValueError("Task status is not backed by its complete attempt history")

    def _path(self, relative):
        path = (self.output / relative).resolve()
        if not path.is_relative_to(self.output):
            raise ValueError("Attempt path escapes batch directory")
        return path

    def _inventory(self, path):
        if not path.is_dir():
            raise ValueError("Completed attempt directory is absent")
        files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".jsonl"})
        if any(p.is_symlink() or not p.resolve().is_relative_to(path) for p in files):
            raise ValueError("Attempt evidence escapes its directory")
        return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    def _verify_completed(self):
        for attempt in self.db.execute("SELECT * FROM attempts WHERE status='COMPLETED'").fetchall():
            path = self._path(attempt["path"])
            hashes = self._inventory(path)
            if hashes != json.loads(attempt["hashes"]):
                raise ValueError("Completed attempt evidence hash mismatch; refusing to skip or overwrite")
            if self._result(self._task(attempt["task_key"]), path, hashes) != json.loads(attempt["result"]):
                raise ValueError("Completed result cache differs from frozen attempt evidence")

    def pending_tasks(self):
        self._validate_state()
        self._verify_completed()
        return [{"key": row["key"], "index": row["ordinal"], "variant": row["variant"],
                 "task_id": row["task_id"], "status": row["status"]}
                for row in self.db.execute("SELECT * FROM tasks WHERE status!='COMPLETED' ORDER BY ordinal")]

    def start(self, key):
        self._validate_state()
        task = self._task(key)
        if task["status"] not in {"PENDING", "INTERRUPTED"}:
            raise ValueError("Only pending or interrupted whole tasks can start a new attempt")
        ordinal = self.db.execute("SELECT COALESCE(MAX(ordinal),0)+1 FROM attempts WHERE task_key=?", (key,)).fetchone()[0]
        relative = f"tasks/{task['ordinal']}/attempt-{ordinal:04d}"
        path = self._path(relative)
        if path.exists():
            raise FileExistsError("New attempt path already exists; refusing to overwrite")
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction():
            self.db.execute("INSERT INTO attempts(task_key,ordinal,path,status,started_at) VALUES(?,?,?,'RUNNING',?)",
                            (key, ordinal, relative, _now()))
            self.db.execute("UPDATE tasks SET status='RUNNING' WHERE key=?", (key,))
        return path

    def _result(self, task, path, hashes):
        required = {"manifest.json", "0.episode.json", "0.evaluation.json", "summary.json"}
        if (not required <= hashes.keys() or {p.name for p in path.glob("*.episode.json")} != {"0.episode.json"} or
                {p.name for p in path.glob("*.evaluation.json")} != {"0.evaluation.json"}):
            raise ValueError("Single-task model_batch evidence is incomplete")
        def read(name):
            return json.loads((path / name).read_bytes())
        manifest, raw, evaluation, summary = (read(name) for name in ("manifest.json", "0.episode.json", "0.evaluation.json", "summary.json"))
        task_id, variant = task["task_id"], task["variant"]
        if (manifest.get("task_ids") != [task_id] or manifest.get("variant") != variant or
                raw.get("task_id") != task_id or raw.get("variant") != variant or
                summary.get("variant") != variant or summary.get("episodes") != 1 or
                summary.get("scope") != "PROJECT_EXTENSION_SCRIPTED_USER_MODEL_RUN" or
                evaluation.get("scope") != "PROJECT_EXTENSION_DEVELOPMENT" or
                raw.get("inference_mode") == "RECORDED_REPLAY"):
            raise ValueError("Single-task model_batch identity or scope mismatch")
        config = manifest["config"]
        if [e["task_id"] for e in config["episodes"]] != [task_id]:
            raise ValueError("Attempt protocol task identity mismatch")
        if hashlib.sha256(_json(config).encode()).hexdigest() != manifest.get("config_sha256"):
            raise ValueError("Attempt protocol hash mismatch")
        for key in ("sources_sha256", "project_commit", "upstream_commit", "model_config"):
            binding_key = f"attempt_{key}" if f"attempt_{key}" in self.binding else key
            if binding_key in self.binding and manifest.get(key) != self.binding[binding_key]:
                raise ValueError(f"Attempt differs from run binding: {key}")
        if "protocol" in self.binding:
            protocol = self.binding["protocol"]
            episodes = [e for e in protocol["episodes"] if e["task_id"] == task_id]
            if len(episodes) != 1 or config != protocol | {"episodes": episodes}:
                raise ValueError("Attempt differs from frozen run protocol")
        model = manifest["model_config"]
        sampling = {k: model[k] for k in ("api_base", "temperature", "seed", "max_tokens", "timeout") if k in model}
        sampling = sampling or {"temperature": 0.0, "seed": 300}
        if raw.get("model") != model["model"] or raw.get("sampling") != sampling or summary.get("model") != model["model"]:
            raise ValueError("Attempt model or sampling mismatch")
        results = summary.get("results", [])
        if len(results) != 1 or results[0].get("task_id") != task_id:
            raise ValueError("Attempt summary task coverage mismatch")
        row = results[0]
        if (evaluation.get("raw_episode_sha256") != hashes["0.episode.json"] or
                any(key not in row or row[key] != value for key, value in evaluation.items()) or
                evaluation.get("termination") != raw.get("completion") or evaluation.get("cost") != raw.get("cost")):
            raise ValueError("Attempt raw/evaluation/summary binding mismatch")
        for key, expected in {"terminal_successes": int(evaluation["terminal_success"]),
                              "strict_passes": int(evaluation["strict_pass"]),
                              "runtime_errors": int("ERROR" in raw["completion"].get("stop_reason", ""))}.items():
            if summary.get(key) != expected:
                raise ValueError("Attempt summary totals mismatch")
        return row

    def complete(self, key, attempt_path):
        self._validate_state()
        task = self._task(key)
        attempt = self.db.execute("SELECT * FROM attempts WHERE task_key=? AND status='RUNNING'", (key,)).fetchone()
        if task["status"] != "RUNNING" or attempt is None or Path(attempt_path).resolve() != self._path(attempt["path"]):
            raise ValueError("Attempt does not own this running task")
        path = self._path(attempt["path"])
        hashes = self._inventory(path)
        result = self._result(task, path, hashes)
        if hashes != self._inventory(path):
            raise ValueError("Attempt evidence changed during completion")
        with self._transaction():
            self.db.execute("UPDATE attempts SET status='COMPLETED',finished_at=?,hashes=?,result=? WHERE task_key=? AND ordinal=?",
                            (_now(), _json(hashes), _json(result), key, attempt["ordinal"]))
            self.db.execute("UPDATE tasks SET status='COMPLETED' WHERE key=?", (key,))
        return result

    def interrupt(self, key, reason="TASK_INTERRUPTED"):
        if reason not in {"TASK_INTERRUPTED", "BUDGET_PAUSED", "BILLING_UNKNOWN", "INVOCATION_INTERRUPTED", "TASK_FAILED"}:
            raise ValueError("Interrupt reason must be a supported fixed code")
        self._validate_state()
        if self._task(key)["status"] != "RUNNING":
            raise ValueError("Only a running task can be interrupted")
        with self._transaction():
            self.db.execute("UPDATE attempts SET status='INTERRUPTED',finished_at=?,reason=? WHERE task_key=? AND status='RUNNING'",
                            (_now(), reason, key))
            self.db.execute("UPDATE tasks SET status='INTERRUPTED' WHERE key=?", (key,))

    def snapshot(self):
        self._validate_state()
        self._verify_completed()
        tasks = []
        for row in self.db.execute("SELECT * FROM tasks ORDER BY ordinal").fetchall():
            attempts = []
            for attempt in self.db.execute("SELECT * FROM attempts WHERE task_key=? ORDER BY ordinal", (row["key"],)).fetchall():
                item = dict(attempt)
                item["source_path"] = str(self._path(item["path"]))
                item["hashes"] = json.loads(item["hashes"]) if item["hashes"] else None
                item["result"] = json.loads(item["result"]) if item["result"] else None
                attempts.append(item)
            tasks.append({"key": row["key"], "index": row["ordinal"], "variant": row["variant"], "task_id": row["task_id"],
                          "status": row["status"], "attempts": attempts,
                          "result": next((a["result"] for a in attempts if a["status"] == "COMPLETED"), None)})
        return {"scope": "WHOLE_TASK_RETRY_NOT_SESSION_CONTINUATION", "binding": self.binding,
                "output": str(self.output), "tasks": tasks,
                "completed_tasks": sum(t["status"] == "COMPLETED" for t in tasks)}
