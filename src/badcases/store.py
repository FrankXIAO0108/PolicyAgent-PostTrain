"""Transactional local index for immutable candidate evidence and source locations."""
from __future__ import annotations

import json
import hashlib
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from src.badcases.schema import CaseState
from contracts.episode import EpisodeEvidence
from contracts.json_io import canonical_json_sha256


class CaseStore:
    def __init__(self, path: Path, *, test_mode: bool = False):
        self.path = Path(path).resolve()
        if self.path.suffix not in {".sqlite", ".sqlite3", ".db"}:
            raise ValueError("Pool path must have a SQLite suffix")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            existing = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if existing and "case_pool_meta" not in existing:
                raise ValueError("Existing database is not a case pool")
            if test_mode and existing and "case_review_meta" not in existing:
                raise ValueError("Existing development pool cannot become a simulated-review test pool")
            db.execute("CREATE TABLE IF NOT EXISTS case_pool_meta (version INTEGER NOT NULL)")
            version = db.execute("SELECT version FROM case_pool_meta").fetchone()
            if version is None:
                db.execute("INSERT INTO case_pool_meta VALUES (1)")
            elif version[0] != 1:
                raise ValueError("Unsupported case pool schema version")
            db.execute("""CREATE TABLE IF NOT EXISTS cases (
                case_id TEXT PRIMARY KEY, origin_key TEXT NOT NULL UNIQUE,
                binding_hash TEXT NOT NULL, task_id TEXT NOT NULL, model TEXT NOT NULL,
                usage_role TEXT NOT NULL, cluster_id TEXT NOT NULL, evidence_json TEXT NOT NULL,
                state_json TEXT NOT NULL, created_at TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS sources (
                case_id TEXT NOT NULL REFERENCES cases(case_id), path TEXT NOT NULL,
                sha256 TEXT NOT NULL, role TEXT NOT NULL, record_index INTEGER,
                PRIMARY KEY(case_id,path,role))""")
            db.execute("""CREATE TABLE IF NOT EXISTS findings (
                case_id TEXT NOT NULL REFERENCES cases(case_id), finding_hash TEXT NOT NULL,
                code TEXT NOT NULL, finding_json TEXT NOT NULL,
                PRIMARY KEY(case_id,finding_hash))""")
            db.execute("CREATE TABLE IF NOT EXISTS case_review_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), test_mode INTEGER NOT NULL)")
            db.execute("INSERT OR IGNORE INTO case_review_meta VALUES (1,?)", (int(test_mode),))
            if test_mode and not db.execute("SELECT test_mode FROM case_review_meta WHERE singleton=1").fetchone()[0]:
                raise ValueError("Development pool cannot accept simulated approvals")
            db.execute("""CREATE TABLE IF NOT EXISTS review_packets (
                packet_id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES cases(case_id),
                expected_revision INTEGER NOT NULL, scope_hash TEXT NOT NULL,
                manifest_hash TEXT NOT NULL, manifest_json TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS case_reviews (
                case_id TEXT NOT NULL REFERENCES cases(case_id), revision INTEGER NOT NULL,
                payload_hash TEXT NOT NULL, payload_json TEXT NOT NULL, received_at TEXT NOT NULL,
                PRIMARY KEY(case_id,revision))""")
            db.execute("""CREATE TABLE IF NOT EXISTS finding_resolutions (
                case_id TEXT NOT NULL, finding_hash TEXT NOT NULL, report_hash TEXT NOT NULL,
                report_json TEXT NOT NULL, resolved_at TEXT NOT NULL,
                PRIMARY KEY(case_id,finding_hash),
                FOREIGN KEY(case_id,finding_hash) REFERENCES findings(case_id,finding_hash))""")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def import_evidence(self, rows: list[EpisodeEvidence]):
        results = []
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for raw in rows:
                # Revalidate even callers passing a model constructed without normal validation.
                evidence = EpisodeEvidence.model_validate(raw.model_dump(mode="json"))
                for ref in evidence.source_refs:
                    content = Path(ref.path).read_bytes()
                    if hashlib.sha256(content).hexdigest().upper() != ref.sha256.upper():
                        raise ValueError("Evidence file changed after adaptation")
                    if ref.role == "RAW":
                        text = content.decode("utf-8-sig")
                        if evidence.source_format == "rollout":
                            source_rows = [json.loads(line) for line in text.splitlines() if line.strip()]
                        elif evidence.source_format == "tau2":
                            source_rows = json.loads(text)["simulations"]
                        else:
                            source_rows = [json.loads(text)]
                        if ref.record_index is None or ref.record_index >= len(source_rows):
                            raise ValueError("Missing or invalid raw record locator")
                        if canonical_json_sha256(source_rows[ref.record_index]) != evidence.record_sha256:
                            raise ValueError("Evidence is bound to a different raw record")
                existing = db.execute("SELECT * FROM cases WHERE origin_key=?", (evidence.origin_key,)).fetchone()
                if existing and (existing["case_id"] != evidence.case_id
                                 or existing["binding_hash"] != evidence.binding_sha256):
                    raise ValueError("Episode evidence changed or provenance/lineage conflict")
                for ref in evidence.source_refs:
                    previous = db.execute("SELECT sha256 FROM sources WHERE path=? AND role=?",
                                          (ref.path, ref.role)).fetchall()
                    if any(r[0] != ref.sha256 for r in previous):
                        raise ValueError("Previously imported frozen source changed")
                created = existing is None
                if created:
                    db.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?)", (
                        evidence.case_id, evidence.origin_key, evidence.binding_sha256, evidence.task_id,
                        str(evidence.versions.get("model", "UNKNOWN")), evidence.usage_role, evidence.cluster_id,
                        evidence.model_dump_json(), CaseState().model_dump_json(), datetime.now(timezone.utc).isoformat(),
                    ))
                for ref in evidence.source_refs:
                    db.execute("INSERT OR IGNORE INTO sources VALUES (?,?,?,?,?)",
                               (evidence.case_id, ref.path, ref.sha256, ref.role, ref.record_index))
                for finding in evidence.findings:
                    db.execute("INSERT OR IGNORE INTO findings VALUES (?,?,?,?)", (
                        evidence.case_id, canonical_json_sha256(finding.model_dump(mode="json")),
                        finding.code, finding.model_dump_json(),
                    ))
                codes = [r[0] for r in db.execute("""SELECT DISTINCT f.code FROM findings f WHERE f.case_id=?
                    AND NOT EXISTS (SELECT 1 FROM finding_resolutions r WHERE r.case_id=f.case_id AND r.finding_hash=f.finding_hash)
                    ORDER BY f.code""",
                                                (evidence.case_id,))]
                db.execute("UPDATE cases SET cluster_id=? WHERE case_id=?",
                           ("cluster-" + canonical_json_sha256(codes).lower(), evidence.case_id))
                results.append({"case_id": evidence.case_id, "created": created})
        return results

    def list_cases(self, *, task_id=None, reason=None, model=None, limit=100):
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        where, parameters = [], []
        for column, value in [("task_id", task_id), ("model", model)]:
            if value is not None:
                where.append(f"c.{column}=?")
                parameters.append(str(value))
        if reason is not None:
            where.append("""EXISTS (SELECT 1 FROM findings f WHERE f.case_id=c.case_id AND f.code=?
                AND NOT EXISTS (SELECT 1 FROM finding_resolutions r WHERE r.case_id=f.case_id AND r.finding_hash=f.finding_hash))""")
            parameters.append(str(reason))
        clause = " WHERE " + " AND ".join(where) if where else ""
        with closing(self._connect()) as db:
            records = db.execute("SELECT c.* FROM cases c" + clause + " ORDER BY created_at,case_id LIMIT ?",
                                 [*parameters, limit]).fetchall()
            return [{"case_id": r["case_id"], "task_id": r["task_id"], "model": r["model"],
                     "usage_role": r["usage_role"], "cluster_id": r["cluster_id"],
                     "occurrence_count": 1, **json.loads(r["state_json"])} for r in records]

    @staticmethod
    def _case_view(db, case_id):
        row = db.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown case: {case_id}")
        sources = [dict(r) for r in db.execute("SELECT path,sha256,role,record_index FROM sources WHERE case_id=? ORDER BY role,path", (case_id,))]
        resolved = [dict(r) for r in db.execute("""SELECT f.finding_json,r.report_hash,r.report_json,r.resolved_at
            FROM finding_resolutions r JOIN findings f USING(case_id,finding_hash) WHERE r.case_id=?""", (case_id,))]
        findings = [json.loads(r[0]) for r in db.execute("""SELECT f.finding_json FROM findings f WHERE f.case_id=?
            AND NOT EXISTS (SELECT 1 FROM finding_resolutions r WHERE r.case_id=f.case_id AND r.finding_hash=f.finding_hash)
            ORDER BY f.code,f.finding_hash""", (case_id,))]
        evidence = json.loads(row["evidence_json"])
        evidence["findings"] = findings
        return {"case_id": case_id, "cluster_id": row["cluster_id"], "created_at": row["created_at"],
                "evidence_binding_sha256": row["binding_hash"],
                "resolved_findings": [{"finding": json.loads(r["finding_json"]), "verification": json.loads(r["report_json"]),
                                       "verification_sha256": r["report_hash"], "resolved_at": r["resolved_at"]} for r in resolved],
                **json.loads(row["state_json"]), "evidence": evidence, "source_locations": sources}

    def get_case(self, case_id):
        with closing(self._connect()) as db:
            return self._case_view(db, case_id)

    def review_history(self, case_id):
        with closing(self._connect()) as db:
            self._case_view(db, case_id)
            return [{"revision": r["revision"], "payload_sha256": r["payload_hash"],
                     "received_at": r["received_at"], "review": json.loads(r["payload_json"])}
                    for r in db.execute("SELECT * FROM case_reviews WHERE case_id=? ORDER BY revision", (case_id,))]

    def verify_lineage(self, case_id, upstream_root):
        from evaluation.lineage import verify_baseline_lineage

        case = self.get_case(case_id)
        refs = {ref["role"]: ref for ref in case["evidence"]["source_refs"]}
        if not {"MANIFEST", "LINEAGE"} <= refs.keys():
            raise ValueError("A bound manifest and lineage configuration are required")
        report = verify_baseline_lineage(refs["MANIFEST"]["path"], refs["LINEAGE"]["path"], upstream_root,
                                        case["evidence"]["task_id"])
        if not report["ready"]:
            return report
        for role, key in [("MANIFEST", "manifest"), ("LINEAGE", "config")]:
            if refs[role]["sha256"] != report["inputs"][key]["sha256"]:
                raise ValueError("Verification inputs differ from case evidence")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for row in db.execute("SELECT finding_hash FROM findings WHERE case_id=? AND code=?",
                                  (case_id, "LINEAGE_CONFIG_HASH_MISMATCH")).fetchall():
                db.execute("INSERT OR IGNORE INTO finding_resolutions VALUES (?,?,?,?,?)",
                           (case_id, row[0], canonical_json_sha256(report), json.dumps(report, ensure_ascii=False),
                            datetime.now(timezone.utc).isoformat()))
            codes = [r[0] for r in db.execute("""SELECT DISTINCT f.code FROM findings f WHERE f.case_id=?
                AND NOT EXISTS (SELECT 1 FROM finding_resolutions r WHERE r.case_id=f.case_id AND r.finding_hash=f.finding_hash)
                ORDER BY f.code""", (case_id,))]
            db.execute("UPDATE cases SET cluster_id=? WHERE case_id=?",
                       ("cluster-" + canonical_json_sha256(codes).lower(), case_id))
        return report

    def cluster_counts(self):
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute("SELECT cluster_id,COUNT(*) AS occurrences FROM cases GROUP BY cluster_id ORDER BY occurrences DESC,cluster_id")]
