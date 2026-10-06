"""Small transactional store shared by the case service and simulator."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

from contracts.provenance import digest


class CaseError(ValueError):
    def __init__(self, code, detail):
        self.code, self.detail = code, detail
        super().__init__(detail)


class Database:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.tx() as db:
            db.execute("CREATE TABLE IF NOT EXISTS objects (kind TEXT, id TEXT, body TEXT NOT NULL, PRIMARY KEY(kind,id))")
            db.execute("CREATE TABLE IF NOT EXISTS journal (seq INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT, body TEXT NOT NULL)")

    @contextmanager
    def tx(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def get(db, kind, key, default=None):
        row = db.execute("SELECT body FROM objects WHERE kind=? AND id=?", (kind, key)).fetchone()
        return json.loads(row[0]) if row else default

    @staticmethod
    def put(db, kind, key, value):
        db.execute("INSERT INTO objects VALUES(?,?,?) ON CONFLICT(kind,id) DO UPDATE SET body=excluded.body",
                   (kind, key, json.dumps(value, ensure_ascii=False, allow_nan=False)))

    @staticmethod
    def all(db, kind):
        return [json.loads(r[0]) for r in db.execute("SELECT body FROM objects WHERE kind=? ORDER BY id", (kind,))]

    @staticmethod
    def audit(db, case_id, kind, actor, data):
        old = db.execute("SELECT body FROM journal WHERE case_id=? ORDER BY seq DESC LIMIT 1", (case_id,)).fetchone()
        previous = json.loads(old[0])["hash"] if old else None
        value = {"kind": kind, "actor": actor, "data": data, "previous_hash": previous}
        value["hash"] = digest(value)
        db.execute("INSERT INTO journal(case_id,body) VALUES(?,?)", (case_id, json.dumps(value, ensure_ascii=False)))
