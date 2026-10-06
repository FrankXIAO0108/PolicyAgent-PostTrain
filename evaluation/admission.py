"""Attach extension evaluation evidence to the existing pending-review case pool."""
import hashlib
import json

from contracts.episode import CandidateFinding, EpisodeEvidence, EvidenceRef
from evaluation.evidence_adapter import adapt_source
from src.badcases.store import CaseStore


def admit(raw_path, evaluation_path, manifest_path, lineage_path, pool_path, task_id):
    rows = adapt_source(raw_path, format_name="stateful", task_id=task_id, manifest_path=manifest_path,
                        lineage_path=lineage_path, include_controls=True)
    result = json.loads(evaluation_path.read_text(encoding="utf-8"))
    reference = EvidenceRef(path=str(evaluation_path.resolve()),
                            sha256=hashlib.sha256(evaluation_path.read_bytes()).hexdigest(),
                            role="PROJECT_EXTENSION_EVALUATION")
    enriched = []
    for row in rows:
        findings = list(row.findings)
        for predicate in result["predicates"]:
            if predicate["verdict"] != "PASS":
                findings.append(CandidateFinding(code="EXTENSION_" + predicate["predicate_id"].upper(),
                                detail=predicate["verdict"] + ": " + predicate["reason"]))
        enriched.append(EpisodeEvidence.model_validate(row.model_dump() | {
            "source_refs": [*row.source_refs, reference], "findings": findings}))
    return CaseStore(pool_path).import_evidence(enriched)
