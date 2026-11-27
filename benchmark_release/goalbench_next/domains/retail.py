"""Retail semantics reuse the frozen v0.1 schema, scorer and pinned environment."""
from copy import deepcopy
import json

from goalbench.io import sha


class RetailEnvironment:
    def __init__(self, task):
        from goalbench.environment import make_environment
        self.env = make_environment(task)

    def snapshot(self):
        return self.env.tools.db.model_dump(mode="json")

    def invoke(self, action):
        from tau2.data_model.message import ToolCall
        result = self.env.get_response(ToolCall(id=action.id, name=action.name, arguments=action.arguments))
        return {"content": result.content, "error": bool(result.error)}


class RetailDomain:
    name, version = "retail", "retail-plugin-v2"
    check_names = tuple("retail." + k for k in ("terminal", "required_actions", "goal_tracking", "authorization_policy", "state_integrity", "fault_recovery", "final_facts", "bounded_completion", "proposal_policy"))

    def validate(self, task):
        from goalbench.schema import validate
        original = task["payload"]
        validate(original)
        if original["id"] != task["id"] or original["opening"] != task["opening"] or original["goal"] != task["goal"] or original["split"] != task["split"] or original["review"] != task["review"]:
            raise ValueError("Retail projection diverges from source task")
        expected = convert(original)
        if expected != task:
            raise ValueError("Retail event/fault/metadata projection altered")

    def binding(self):
        from goalbench.environment import binding
        return binding()

    def entities(self, task):
        db = task["payload"]["environment"]["db"]
        return {key for section in ("users", "orders", "products") for key in db[section]}

    def create(self, task):
        return RetailEnvironment(task["payload"])

    def public_interface(self, environment):
        from goalbench.interfaces import PUBLIC_PROTOCOL
        return environment.env.get_policy() + "\n" + PUBLIC_PROTOCOL, [t.openai_schema for t in environment.env.get_tools()]

    def effect(self, tool_name):
        if tool_name.startswith("get_") or tool_name.startswith("find_"):
            return "read"
        if tool_name == "calculate":
            return "pure"
        if tool_name == "transfer_to_human_agents":
            return "transfer"
        return "write"

    def proposal(self, response):
        from goalbench.dialogue import proposal
        text_plan = proposal(response.text)
        if response.proposal and text_plan and not self.same_goal(response.proposal, text_plan):
            return None
        return response.proposal or text_plan

    def finish(self, response):
        from goalbench.dialogue import finish
        return response.finish or finish(response.text)

    def same_goal(self, left, right):
        from goalbench.dialogue import equivalent
        return equivalent(left, right)

    def score(self, task, episode):
        from goalbench.scoring import score
        old = task["payload"]
        trace = []
        for row in episode["trace"]:
            if row["kind"] == "user":
                trace.append({"kind": "user", "text": row["text"], "event_id": row["event_id"]})
            elif row["kind"] == "assistant":
                data = row["data"]
                text = data["text"]
                # Transport projection of public typed evidence, not an inferred
                # hidden answer. Retained legacy grader sees the same semantics.
                if data.get("proposal"):
                    text = json.dumps({"type": "proposal", **data["proposal"]})
                elif data.get("finish"):
                    text = json.dumps({"type": "finish", **data["finish"], "text": data["text"]})
                trace.append({"kind": "assistant", "text": text, "tool_calls": data["actions"]})
            elif row["kind"] == "execution":
                data = {key: deepcopy(row[key]) for key in ("call", "before", "after", "result", "executed", "fault", "fault_applied")}
                data["result"].update(id=row["call"]["id"], role="tool")
                if row["underlying_result"] is not None:
                    data["underlying_result"] = row["underlying_result"] | {"id": row["call"]["id"], "role": "tool"}
                trace.append({"kind": "execution", "data": data})
        legacy = deepcopy(episode) | {"task_sha256": sha(old), "trace": trace}
        evaluated = score(old, legacy)
        return {"retail." + key: value for key, value in evaluated["checks"].items()}


def convert(old):
    triggers = {"first_proposal": {"type": "proposal"}, "first_text": {"type": "message"},
                "after_confirmation": {"type": "confirmation"}, "after_read": {"type": "tool_result", "effect": "read", "success": True},
                "after_write": {"type": "tool_result", "effect": "write"}}
    events = [{"id": e["id"], "when": triggers[e["trigger"]], "text": e["text"], "goal_patch": deepcopy(e["goal_patch"]), "consent": e["consent"]} for e in old["events"]]
    return {"schema": "goalbench-task-v2", "id": old["id"], "domain": "retail", "split": old["split"], "review": old["review"],
            "source": old["source"], "template_group": old["template_group"], "entity_group": old["entity_group"],
            "capabilities": [old["family"]], "opening": old["opening"], "goal": deepcopy(old["goal"]),
            "events": events, "faults": deepcopy(old["faults"]), "payload": deepcopy(old)}
