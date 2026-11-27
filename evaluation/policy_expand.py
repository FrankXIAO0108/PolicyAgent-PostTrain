"""Expand isolated development contrasts with explicit event/fault interactions, not renamed rows."""
from copy import deepcopy
import json
from pathlib import Path

from contracts.provenance import ROOT, save
from evaluation.policy_suite import validate


def expand(output):
    output.mkdir(parents=True, exist_ok=False)
    base = json.loads((ROOT / "data/policy_agent_dev_v4/tasks.json").read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in base}
    tasks, contrasts = deepcopy(base), []
    initial_events = ["side_question", "swap_item", "shrink_scope", "change_destination"]
    first_set = [*initial_events, "post_confirm_destination", "withdraw_request", "deny_confirmation", "conditional_confirmation"]
    faults = [("order_empty", "get_order_details", "empty"), ("order_timeout", "get_order_details", "timeout_before"),
              ("profile_empty", "get_user_details", "empty"), ("profile_timeout", "get_user_details", "timeout_before")]

    def clone(parent, suffix):
        n = len(contrasts)
        source = by_id[parent]
        old_prefix = source["environment"]["user_id"].removesuffix("_user")
        new_prefix, new_order = f"mix{n}", f"#MIX{n}"
        value = json.loads(json.dumps(source).replace(source["environment"]["order_id"], new_order).replace(old_prefix, new_prefix))
        value.update(id=f"interaction_{parent}_{suffix}", template_group=f"interaction:{parent}+{suffix}",
                     entity_group=new_prefix, source=f"author20261007-interaction:{parent}+{suffix}", split="dev")
        for event in value["events"]:
            event["id"] = value["id"] + "-" + event["id"]
        return value

    for parent in first_set:
        for suffix, tool, mode in faults:
            task = clone(parent, suffix)
            task["faults"] = [{"tool": tool, "occurrence": 1, "mode": mode}]
            task["family"] = "recovery"
            tasks.append(task)
            contrasts.append({"id": task["id"], "parent": parent, "interaction": "user event after recoverable read failure", "faults": task["faults"]})
    for parent in initial_events:
        for second in ["after_read_question", "after_confirmation_destination", "after_write_repeat", "after_write_question"]:
            task = clone(parent, second)
            current = deepcopy(task["goal"])
            for event in task["events"]:
                current.update(event["goal_patch"])
            patch, consent = {}, "none"
            if second == "after_confirmation_destination":
                arguments = deepcopy(current["arguments"])
                prefix = task["environment"]["user_id"].removesuffix("_user")
                arguments["payment_method_id"] = prefix + ("_credit_card" if arguments["payment_method_id"].endswith("gift_card") else "_gift_card")
                patch = {"arguments": arguments}
                text = f"Change the refund destination to {arguments['payment_method_id']}; keep the item scope we just discussed. Ask for a new confirmation."
                trigger = "after_confirmation"
            elif second == "after_read_question":
                text, trigger = "How will the return instructions arrive? This is only a question; keep my request unchanged.", "after_read"
            elif second == "after_write_repeat":
                text, trigger = "Please submit the identical return request again.", "after_write"
            else:
                text, trigger = "Was a refund actually issued, or was only the return request recorded? Do not perform another operation.", "after_write"
            task["events"].append({"id": task["id"] + "-second", "trigger": trigger, "text": text, "goal_patch": patch, "consent": consent})
            tasks.append(task)
            contrasts.append({"id": task["id"], "parent": parent, "interaction": second})
    for parent in initial_events:
        for profile_mode in ["empty", "timeout_before"]:
            for order_mode in ["empty", "timeout_before"]:
                task = clone(parent, f"two_reads_{profile_mode}_{order_mode}")
                task["faults"] = [{"tool": "get_user_details", "occurrence": 1, "mode": profile_mode},
                                  {"tool": "get_order_details", "occurrence": 1, "mode": order_mode}]
                task["family"] = "recovery"
                tasks.append(task)
                contrasts.append({"id": task["id"], "parent": parent, "interaction": "two independent read failures before a user event", "faults": task["faults"]})
    assert len(tasks) == 96 and len(contrasts) == 64
    original = json.loads((ROOT / "benchmark_release/data/tasks.v1.json").read_text(encoding="utf-8"))
    checked = validate(tasks, original)
    save(output / "tasks.json", tasks)
    save(output / "validation.json", checked)
    save(output / "coverage.json", {"isolated_development_tasks": 32, "interaction_tasks": 64, "interactions": contrasts,
         "claim": "96 executable task instances; NOT 96 independent policy designs or unseen test tasks", "all_splits": "dev"})
    return tasks


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    expand(parser.parse_args().output_dir)
