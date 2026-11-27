"""Tool replay without importing any controller or its validator."""
from goalbench.environment import make_environment
from goalbench.io import sha


def verify_replay(task, episode):
    from tau2.data_model.message import ToolCall
    if sha(task) != episode["task_sha256"]:
        raise ValueError("Task binding mismatch")
    env = make_environment(task)
    if env.tools.db.model_dump(mode="json") != episode["initial_state"]:
        raise ValueError("Initial fixture state drift")
    checked = []
    for i, row in enumerate(episode["trace"]):
        if row["kind"] != "execution":
            continue
        data = row["data"]
        before = env.tools.db.model_dump(mode="json")
        if before != data["before"]:
            raise ValueError("Replay pre-state mismatch")
        if data.get("executed"):
            observed = env.get_response(ToolCall.model_validate(data["call"])).model_dump(mode="json")
            reference = data.get("underlying_result", data["result"])
            for field in ("id", "content", "error"):
                if observed.get(field) != reference.get(field):
                    raise ValueError("Replay tool response mismatch")
        if env.tools.db.model_dump(mode="json") != data["after"]:
            raise ValueError("Replay post-state mismatch")
        checked.append(f"/trace/{i}")
    if env.tools.db.model_dump(mode="json") != episode["final_state"]:
        raise ValueError("Replay final state mismatch")
    return {"status": "PASS", "executions": len(checked), "evidence": checked,
            "scope": "Independent raw tool/state replay, not human semantic review"}
