"""Second Agent integration without edits to kernel, task schema or domain scorer."""
import json
import re

from goalbench_next.registry import defaults
from goalbench_next.adapters.workspace import WorkspaceRuleAdapter
from goalbench_next.adapters.callable import FunctionAdapter
from goalbench_next.contracts import Action, Decision


def batch_factory(lookahead=True):
    delegate = WorkspaceRuleAdapter()
    def step(observation):
        if not lookahead:
            return delegate.step(observation)
        if len(observation.history) == 1:
            return Decision(actions=[Action("list_documents", {})])
        last = observation.history[-1]
        if last["role"] == "tool" and last["name"] == "list_documents" and not last.get("error"):
            choices = json.loads(last["content"])
            requested = re.search(r"Publish ([a-z0-9_]+)", observation.history[0]["content"])[1]
            # Both identifiers come from public user/tool evidence.
            selected = [requested] + [k for k in choices if k != requested][:1]
            return Decision(actions=[Action("read_document", {"document_id": k}) for k in selected])
        return delegate.step(observation)
    return FunctionAdapter(step, name="workspace-batch")


def build_registry():
    registry = defaults()
    registry.add_adapter("workspace-batch", batch_factory, "workspace-batch-v1", config={"lookahead": True},
                         supports=["workspace"], mode="SCRIPTED_ENGINEERING")
    return registry
