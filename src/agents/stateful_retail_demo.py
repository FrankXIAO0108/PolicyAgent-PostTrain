"""Offline scripted-policy demo against real, fresh tau2 Retail memory state."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from loguru import logger
from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.domains.retail.environment import get_environment

from src.agents.stateful_retail_agent import StatefulRetailAgent


def run_demo():
    env = get_environment()
    order = next(o for o in env.tools.db.orders.values() if o.status == "pending")
    user = env.tools.db.users[order.user_id]
    agent = StatefulRetailAgent(tools=env.get_tools(), domain_policy=env.get_policy(), llm="offline-script")
    state = agent.get_init_state()

    def turn(incoming, proposal=None):
        with patch("src.agents.stateful_retail_agent.generate",
                   side_effect=(None if proposal else AssertionError("Unexpected model call")),
                   return_value=proposal):
            reply, _ = agent.generate_next_message(incoming, state)
        return reply

    def action(name, **arguments):
        return AssistantMessage(role="assistant", tool_calls=[
            ToolCall(id="scripted-proposal", name=name, arguments=arguments),
        ])

    def user_message(text):
        return UserMessage(role="user", content=text)

    for name, arguments in [
        ("find_user_id_by_email", {"email": user.email}),
        ("get_user_details", {"user_id": user.user_id}),
        ("get_order_details", {"order_id": order.order_id}),
    ]:
        text = f"My email is {user.email}" if name == "find_user_id_by_email" else "Please check the required information."
        reply = turn(user_message(text), action(name, **arguments))
        if not reply.tool_calls:
            raise RuntimeError("Read unexpectedly blocked")
        response = env.get_response(reply.tool_calls[0])
        if response.error:
            raise RuntimeError("Local read failed")
        turn(response, AssistantMessage.text("Information checked."))

    first = turn(user_message("Please cancel my entire order."),
                 action("cancel_pending_order", order_id=order.order_id, reason="no longer needed"))
    blocked_before_confirmation = not first.tool_calls and order.status == "pending"
    changed = turn(user_message("Yes, but I ordered by mistake; use that reason instead."),
                   action("cancel_pending_order", order_id=order.order_id, reason="ordered by mistake"))
    revision_requires_confirmation = not changed.tool_calls and order.status == "pending"
    approved = turn(user_message("yes"))
    if not approved.tool_calls:
        raise RuntimeError("Explicit approval did not release the expected call")
    response = env.get_response(approved.tool_calls[0])
    turn(response, AssistantMessage.text("The tool returned the cancellation result."))
    summary = {
        "scope": "offline_scripted_policy_real_tau2_tools_not_model_evaluation",
        "external_model_calls": 0,
        "order_id": order.order_id,
        "blocked_before_confirmation": blocked_before_confirmation,
        "revision_requires_confirmation": revision_requires_confirmation,
        "versions": [p.version for p in state.plans],
        "plan_statuses": [p.status for p in state.plans],
        "final_order_status": order.status,
        "final_cancel_reason": order.cancel_reason,
        "executed_write_count": sum(p.call_id is not None for p in state.plans),
    }
    if not (blocked_before_confirmation and revision_requires_confirmation
            and summary["plan_statuses"] == ["SUPERSEDED", "SUCCEEDED"]
            and summary["executed_write_count"] == 1):
        raise RuntimeError("Demo invariants failed")
    return summary, state.model_dump(mode="json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New directory only; never overwrite evidence")
    args = parser.parse_args()
    if args.output_dir and args.output_dir.exists():
        raise FileExistsError("Use a new output directory")
    logger.disable("tau2")
    summary, state = run_demo()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        root = Path(__file__).resolve().parents[2]
        import tau2
        from agent import stateful, write_contract
        from tau2.domains.retail.utils import RETAIL_DB_PATH, RETAIL_POLICY_PATH

        upstream = Path(tau2.__file__).resolve().parents[2]
        def commit(path):
            return subprocess.check_output(
                ["git", "-c", f"safe.directory={path.as_posix()}", "-C", str(path), "rev-parse", "HEAD"],
                text=True,
            ).strip()

        manifest = {"project_commit": commit(root), "upstream_commit": commit(upstream),
                    "command_argv": sys.argv, "python": sys.version,
                    "scope": summary["scope"], "order_id": summary["order_id"],
                    "input_sha256": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                     for p in [RETAIL_DB_PATH, RETAIL_POLICY_PATH]},
                    "sources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in [Path(__file__), Path(stateful.__file__),
                                                Path(write_contract.__file__)]},
                    "policy_sha256": hashlib.sha256(state["system_messages"][0]["content"].encode()).hexdigest()}
        for filename, value in [("summary.json", summary), ("state_and_trace.json", state),
                                ("manifest.json", manifest)]:
            (args.output_dir / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
