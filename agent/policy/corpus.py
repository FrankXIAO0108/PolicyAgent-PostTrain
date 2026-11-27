import hashlib
import json
from pathlib import Path

from contracts.provenance import PIN, ROOT, digest, git


def corpus():
    import tau2
    upstream = Path(tau2.__file__).resolve().parents[2]
    if git(upstream, "rev-parse", "HEAD") != PIN or git(upstream, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Policy requires the unchanged pinned upstream checkout")
    from tau2.domains.retail.utils import RETAIL_POLICY_PATH
    path = Path(RETAIL_POLICY_PATH)
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    clauses, section, cursor = [], "General", 0
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        start = text.find(block, cursor)
        cursor = start + len(block)
        if block.lstrip().startswith("#"):
            section = block.lstrip("# ").strip()
            continue
        operation = None
        for title, name in [("Return delivered order", "return_delivered_order_items"),
                            ("Exchange delivered order", "exchange_delivered_order_items"),
                            ("Cancel pending order", "cancel_pending_order"),
                            ("Modify items", "modify_pending_order_items"),
                            ("Modify payment", "modify_pending_order_payment")]:
            if section == title:
                operation = name
        operations = [operation] if operation else []
        if section == "Modify pending order":
            operations = ["modify_pending_order_items", "modify_pending_order_address", "modify_pending_order_payment"]
        if section == "Generic action rules" and block.startswith("Exchange or modify"):
            operations = ["exchange_delivered_order_items", "modify_pending_order_items"]
        rule = None
        if block.startswith("At the beginning"):
            rule = "identity"
        elif block.startswith("Before taking any action"):
            rule = "confirmation"
        elif block.startswith("The refund must"):
            rule = "return_destination"
        elif section == "Return delivered order" and block.startswith("An order"):
            rule = "return_status"
        elif section == "Return delivered order" and block.startswith("After user confirmation"):
            rule = "return_effect"
        elif section == "Return delivered order" and block.startswith("The user needs to confirm"):
            rule = "return_scope"
        clauses.append({"policy_id": f"tau2.retail.{len(clauses):03d}", "version": PIN, "backend": "tau2",
                        "source_type": "UPSTREAM_POLICY", "source": f"tau2@{PIN}:data/tau2/domains/retail/policy.md",
                        "source_sha256": hashlib.sha256(raw).hexdigest(), "section": section,
                        "line_start": text[:start].count("\n") + 1, "line_end": text[:cursor].count("\n") + 1,
                        "text": block.strip(), "operation": operation, "operations": operations, "rule_key": rule,
                        "required_order_status": "delivered" if rule == "return_status" else None})
    synthetic_path = ROOT / "configs/case_policy_simulation_v1.json"
    synthetic = json.loads(synthetic_path.read_text(encoding="utf-8"))
    for issue, rule in synthetic["platform"].items():
        clauses.append({"policy_id": "project.case." + issue, "version": synthetic["version"], "backend": "case_simulation",
                        "source_type": "PROJECT_SYNTHETIC", "source": "configs/case_policy_simulation_v1.json#/platform/" + issue,
                        "source_sha256": hashlib.sha256(synthetic_path.read_bytes()).hexdigest(), "section": issue,
                        "text": "Project-authored simulation rule: " + issue + " " + json.dumps(rule, ensure_ascii=False),
                        "operation": None, "rule_key": issue, "conditions": rule, "required_order_status": None})
    return {"schema": "policy-corpus-v1", "clauses": clauses, "full_tau2_policy": text,
            "sha256": digest(clauses), "upstream_commit": PIN}


def applicability(clause, operation, facts):
    operations = clause.get("operations", [clause["operation"]] if clause["operation"] else [])
    if operations and operation and operation not in operations:
        return {"applicability": "NOT_APPLICABLE", "eligibility": "UNKNOWN"}
    required = clause.get("required_order_status")
    status = facts.get("order", {}).get("status")
    return {"applicability": "APPLIES" if operation or not clause["operation"] else "UNKNOWN",
            "eligibility": "UNKNOWN" if required and status is None else "DENIED" if required and status != required else "ELIGIBLE_BY_STATUS_ONLY" if required else "NOT_DECIDED_BY_THIS_CLAUSE"}
