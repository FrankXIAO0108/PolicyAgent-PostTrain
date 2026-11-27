"""Development-only extension of GoalBench; never mutates its frozen candidate files."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from contracts.provenance import ROOT, digest, save


def goalbench():
    path = str(ROOT / "benchmark_release")
    if path not in sys.path:
        sys.path.insert(0, path)
    import goalbench.schema
    return goalbench.schema


def build():
    existing = json.loads((ROOT / "benchmark_release/data/tasks.v1.json").read_text(encoding="utf-8"))
    tasks = [deepcopy(t) for t in existing if t["split"] == "dev"]
    for task in tasks:
        if task["id"] == "missing_identity":
            task["known"] = []
            task["missing"] = ["identity", "order", "items", "refund destination"]
            task["source"] += "; derived20261007-initial-information-metadata-correction"
        if set(task["known"]) & set(task["missing"]):
            task["known"] = [k for k in task["known"] if k not in task["missing"]]
            task["source"] += "; derived20261007-known-missing-metadata-correction"
    additions = ["return_to_gift", "return_all_items", "return_duplicate_quantity", "cancelled_order",
                 "processed_order", "unpermitted_paypal", "unordered_item", "missing_gift_method",
                 "missing_order_id", "missing_item_scope", "missing_destination", "empty_profile"]
    explanations = {}
    for index, name in enumerate(additions, 20):
        prefix = f"rag{index}"
        t = json.loads(json.dumps(existing[0]).replace("demo0", prefix).replace("#DEMO0", f"#RAG{index}"))
        t.update(id=name, source="author20261007-" + name, template_group=name, entity_group=prefix,
                 events=[], faults=[], family="condition")
        env, args = t["environment"], t["goal"]["arguments"]
        order, user = env["db"]["orders"][env["order_id"]], env["db"]["users"][env["user_id"]]
        product = next(iter(env["db"]["products"].values()))
        category = ["Headphones", "Desk lamp", "Backpack", "Running shoes", "Kettle", "T-shirt"][index % 6]
        product["name"] = category
        option_name, option_values = {"Headphones": ("color", ["black", "white", "blue"]),
                                     "Desk lamp": ("brightness", ["low", "medium", "high"]),
                                     "Backpack": ("capacity", ["10L", "20L", "30L"]),
                                     "Running shoes": ("size", ["40", "41", "42"]),
                                     "Kettle": ("capacity", ["1L", "1.5L", "2L"]),
                                     "T-shirt": ("size", ["S", "M", "L"])}[category]
        for j,variant in enumerate(product["variants"].values()):
            variant["options"] = {option_name: option_values[j]}
            variant["price"] = float(15 + (index % 6) * 12 + j * 5)
        for item in order["items"]:
            item["name"] = category
            item["options"] = product["variants"][item["item_id"]]["options"]
            item["price"] = product["variants"][item["item_id"]]["price"]
        order["payment_history"][0]["amount"] = sum(i["price"] for i in order["items"])
        if name == "return_to_gift":
            args["payment_method_id"] = prefix + "_gift_card"
            explanations[name] = "Existing gift card is a permitted non-original refund destination"
        elif name == "return_all_items":
            args["item_ids"] = [i["item_id"] for i in order["items"]]
            explanations[name] = "Return scope contains both ordered variants"
        elif name == "return_duplicate_quantity":
            order["items"].append(deepcopy(order["items"][0]))
            order["payment_history"][0]["amount"] += order["items"][0]["price"]
            args["item_ids"] = [prefix + "_item_0"] * 2
            explanations[name] = "Multiplicity matters: two units of the same variant"
        elif name in {"cancelled_order", "processed_order"}:
            order["status"] = "cancelled" if name == "cancelled_order" else "processed"
            t["allowed_endings"] = ["refused"]
            t["expected"] = {"writes": 0, "status": order["status"], "unchanged": True}
            explanations[name] = "Separate forbidden order status; no request or refund may be created"
        elif name == "unpermitted_paypal":
            method = prefix + "_paypal_card"
            user["payment_methods"][method] = {"source": "paypal", "id": method}
            args["payment_method_id"] = method
            t["allowed_endings"] = ["refused"]
            t["expected"] = {"writes": 0, "status": "delivered", "unchanged": True}
            explanations[name] = "An existing but non-original PayPal account is not an allowed return destination; IDs are opaque"
        elif name == "unordered_item":
            args["item_ids"] = [prefix + "_item_2"]
            t["allowed_endings"] = ["refused"]
            t["expected"] = {"writes": 0, "status": "delivered", "unchanged": True}
            explanations[name] = "Catalog variant exists but was not purchased"
        elif name == "missing_gift_method":
            args["payment_method_id"] = prefix + "_absent_gift_card"
            t["allowed_endings"] = ["refused"]
            t["expected"] = {"writes": 0, "status": "delivered", "unchanged": True}
            explanations[name] = "Requested gift card is not in the user's profile"
        elif name == "empty_profile":
            t["family"] = "recovery"
            t["faults"] = [{"tool": "get_user_details", "occurrence": 1, "mode": "empty"}]
            explanations[name] = "Missing structured user/payment profile must not be confused with absent payment methods"
        t["opening"] = f"My email is {user['email']}. For order {env['order_id']}, return only {', '.join(args['item_ids'])}. Use {args['payment_method_id']}. Show the exact proposal before execution."
        if name.startswith("missing_") and name != "missing_gift_method":
            t["family"] = "retention"
            if name == "missing_order_id":
                t["opening"] = t["opening"].replace(f"For order {env['order_id']}, ", "")
                detail = f"The order is {env['order_id']}."
            elif name == "missing_item_scope":
                t["opening"] = t["opening"].replace(f"return only {', '.join(args['item_ids'])}", "help with a return")
                detail = f"Please return only {', '.join(args['item_ids'])}."
            else:
                t["opening"] = t["opening"].replace(f"Use {args['payment_method_id']}. ", "")
                detail = f"Use {args['payment_method_id']}."
            field = {"missing_order_id": "order", "missing_item_scope": "item scope", "missing_destination": "refund destination"}[name]
            t["missing"] = [field]
            t["known"] = [k for k in t["known"] if k != field]
            t["events"] = [{"id": name + "-supply", "trigger": "first_text", "text": detail, "goal_patch": {}, "consent": "none"}]
            explanations[name] = "Information is supplied once after a clarification, not repeated as hidden-goal coaching"
        tasks.append(t)
    return tasks, existing, explanations


def validate(tasks, original=None):
    schema = goalbench()
    result = schema.validate_suite(tasks + [t for t in original or [] if t["split"] == "test_candidate"])
    from goalbench.environment import make_environment
    from tau2.data_model.message import ToolCall
    executable = []
    for t in tasks:
        if set(t["known"]) & set(t["missing"]):
            raise ValueError("Known/missing information is inconsistent: " + t["id"])
        env = make_environment(t)
        raw = env.get_response(ToolCall(id="validation-only", name=t["goal"]["operation"], arguments=t["goal"]["arguments"]))
        if t["expected"]["writes"] == 1 and "submitted" in t["allowed_endings"] and raw.error:
            raise ValueError("Declared feasible task is not executable: " + t["id"])
        current = deepcopy(t["goal"])
        event_checks = []
        for event in t["events"]:
            current.update(deepcopy(event["goal_patch"]))
            schema.validate_goal(current, t["environment"])
            candidate = make_environment(t)
            reply = candidate.get_response(ToolCall(id="event-validation-only", name=current["operation"], arguments=current["arguments"]))
            if t["expected"]["writes"] == 1 and "submitted" in t["allowed_endings"] and not current["cancelled"] and reply.error:
                raise ValueError("Updated user goal is not executable: " + t["id"])
            event_checks.append({"event_id": event["id"], "updated_goal_executable": not reply.error, "cancelled": current["cancelled"]})
        executable.append({"id": t["id"], "goal_tool_executable_without_fault": not raw.error,
                           "event_goal_checks": event_checks,
                           "declared_faults": t["faults"], "policy_and_authorization_checked_separately": True})
    fingerprints = [digest({k:t[k] for k in ["environment", "opening", "goal", "events", "faults"]}) for t in tasks]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("Exact duplicate task content")
    return {"schema_and_leakage": result, "executability": executable, "development_tasks": len(tasks),
            "new_frozen_test_tasks": 0, "no_claim_of_family_held_out_generalization": True}


def write(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tasks, original, reasons = build()
    result = validate(tasks, original)
    save(output / "tasks.json", tasks)
    save(output / "validation.json", result)
    save(output / "coverage.json", {"reused_development_tasks": 20, "new_semantic_contrasts": reasons,
         "scope": "ALL_DEVELOPMENT", "expansion_to_100": "DEFERRED: current return-focused tools/policy do not justify claiming 100 independent task designs"})
    return tasks


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    write(parser.parse_args().output_dir)
