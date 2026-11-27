"""Uniform adapter: public messages in; public assistant/tool proposals out."""
from typing import Protocol, Any


class AgentAdapter(Protocol):
    def turn(self, incoming: Any) -> Any: ...
    def execute(self, call: Any, fault: str | None = None) -> Any: ...
    def record(self, reason: str) -> dict: ...


PUBLIC_PROTOCOL = """
For test-user interoperability, expose an exact proposal before a write using a text
JSON object {"type":"proposal","operation":"tool_name","arguments":{...}}.
This is a proposal, not execution. Obtain explicit confirmation; parameter changes
require a new proposal and confirmation. Tools remain the actual execution interface.
If the host renders a proposal, use that host proposal instead of duplicating it.
When finished, use a text JSON object {"type":"finish","outcome":"submitted|cancelled|refused|transferred|unknown",
"order_id":"...","item_ids":[...],"payment_method_id":"...","refund_issued":false,"text":"truthful explanation"}.
submitted means a return/exchange request only. Never assert a refund without evidence.
These are communication schemas, not task answers. One tool call per assistant turn.
""".strip()
