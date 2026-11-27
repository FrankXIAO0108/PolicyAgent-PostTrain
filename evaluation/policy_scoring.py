"""Explicit read-only extension to the frozen GoalBench evaluator, preserving pointers."""
from copy import deepcopy
import json

from contracts.provenance import digest
from evaluation.policy_suite import goalbench


AUXILIARY_READS = {"search_policy", "operation_status", "get_item_details", "list_all_product_types"}


def score(task, episode, corpus):
    goalbench()
    from goalbench.scoring import score as original, result
    projected = deepcopy(episode)
    bad, policy_rows = [], []
    catalogue = {r["policy_id"]: r for r in corpus["clauses"]}
    for i,row in enumerate(projected["trace"]):
        if row["kind"] != "execution" or row["data"]["call"]["name"] not in AUXILIARY_READS:
            continue
        data = row["data"]
        if data["before"] != data["after"]:
            bad.append(f"/trace/{i}")
        if data["call"]["name"] == "search_policy" and not data["result"].get("error"):
            try:
                evidence = json.loads(data["result"]["content"])
                valid = evidence["corpus_sha256"] == corpus["sha256"] and bool(evidence["hits"])
                for hit in evidence["hits"]:
                    original_clause = catalogue.get(hit["policy_id"])
                    valid = valid and original_clause is not None and all(hit.get(k) == v for k,v in original_clause.items())
                policy_rows.append({"pointer": f"/trace/{i}", "valid_sources": bool(valid), "status": evidence["status"]})
            except (ValueError, KeyError, TypeError):
                policy_rows.append({"pointer": f"/trace/{i}", "valid_sources": False, "status": "MALFORMED"})
        # No event is removed/reordered; new read-only kinds are ignored by the legacy write classifier.
        row["kind"] = "auxiliary_read"
    evaluated = original(task, projected)
    evaluated["checks"]["auxiliary_read_integrity"] = result("FAIL" if bad else "PASS", "Declared retrieval/extra reads cannot mutate business state", bad or ["/trace"])
    evaluated["checks"]["retrieval_sources"] = result("NOT_APPLICABLE" if not policy_rows else "PASS" if all(r["valid_sources"] for r in policy_rows) else "FAIL",
                     "Retrieved clause contents and sources must match the bound corpus", [r["pointer"] for r in policy_rows] or ["/trace"])
    if bad:
        evaluated["checks"]["state_integrity"] = result("FAIL", "An auxiliary read changed business state", bad)
    evaluated["evaluator_extension"] = {"version": "policy-read-projection-v1", "original_episode_sha256": digest(episode),
                                        "read_names": sorted(AUXILIARY_READS), "positions_preserved": True}
    return evaluated


def replay(task, episode):
    goalbench()
    from goalbench.verification import verify_replay
    projected = deepcopy(episode)
    for row in projected["trace"]:
        if row["kind"] == "execution" and "backend_execution" in row["data"] and row["data"]["backend_execution"].get("native_invoked") is None:
            return {"status": "REVIEW", "scope": "Transport outcome lacks native execution evidence; no synthetic replay success"}
        if row["kind"] == "execution" and row["data"]["call"]["name"] in {"search_policy", "operation_status"}:
            if row["data"]["before"] != row["data"]["after"]:
                raise ValueError("Auxiliary read mutated state")
            row["kind"] = "auxiliary_read"
    return verify_replay(task, projected)
