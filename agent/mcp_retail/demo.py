"""Independent MCP client discovery/read/authorization/idempotency smoke."""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import time

from agent.mcp_retail.business import signature
from agent.mcp_retail.client import MCPClient
from agent.runtime import extension_environment
from agent.policy.corpus import corpus
from contracts.provenance import digest, provenance, save


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    env, key = extension_environment(), secrets.token_hex(32)
    fixture = output / "fixture.json"
    initial = env.tools.db.model_dump(mode="json")
    save(fixture, {"db": initial, "principal": "ext_user"})
    settings = {"RETAIL_MCP_FIXTURE": str(fixture.resolve()), "RETAIL_MCP_STORE": str((output / "business.sqlite3").resolve()),
                "RETAIL_CONTROL_KEY": key, "POLICYAGENT_TAU2_ROOT": os.environ.get("POLICYAGENT_TAU2_ROOT", ""), "PYTHONUTF8": "1"}
    client = MCPClient(sys.executable, settings, output)
    trace = []
    def invoke(name, args):
        value = client.call(name, args)
        trace.append({"tool": name, "arguments": {k:v for k,v in args.items() if k != "_control"}, "result": value})
        return value
    try:
        save(output / "discovery.json", client.discovered)
        invoke("find_user_id_by_email", {"email": "aftersales@example.test"})
        invoke("get_user_details", {"user_id": "ext_user"})
        order = json.loads(invoke("get_order_details", {"order_id": "#EXT001"})["content"])
        args = {"order_id": "#EXT001", "item_ids": ["ext_item_0"], "payment_method_id": "credit_card_ext"}
        denied = invoke("return_delivered_order_items", args)
        assert denied["execution_state"] == "NOT_EXECUTED"
        payload = {"principal": "ext_user", "tool": "return_delivered_order_items", "arguments": args,
                   "corpus_sha256": corpus()["sha256"],
                   "command_id": "standalone-confirmed-1", "user_text": "yes", "expires_at": time.time()+120,
                   "order_sha256": digest(order), "confirmation_origin": "SCRIPTED_TEST_USER"}
        proof = {"payload": payload, "signature": signature(key, payload)}
        signed = args | {"_call_id": payload["command_id"], "_control": proof}
        first = invoke("return_delivered_order_items", signed)
        repeated = invoke("return_delivered_order_items", signed)
        receipt = invoke("operation_status", {"command_id": payload["command_id"]})
        assert first["execution_state"] == "SUCCEEDED" and first["content"] == repeated["content"] and repeated["receipt_reused"]
        assert json.loads(receipt["content"])["result"] == first
        save(output / "trace.json", trace)
        summary = {"transport": "MCP_STDIO", "protocol_version": client.protocol_version,
                   "discovered_tools": len(client.discovered["tools"]), "unsigned_write_denied": True,
                   "signed_write_succeeded": True, "duplicate_write_reused_receipt": True,
                   "external_model_calls": 0, "real_merchant": False}
        save(output / "summary.json", summary)
        save(output / "manifest.json", provenance({"scope": "INDEPENDENT_MCP_CLIENT_SIMULATION"}))
        return summary
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output_dir)))
