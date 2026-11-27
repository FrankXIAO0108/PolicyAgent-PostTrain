"""Real MCP stdio server. Stdout is exclusively MCP JSON-RPC."""
import asyncio
import json
import os
from pathlib import Path
import secrets
import sys

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool
from loguru import logger

from agent.mcp_retail.business import RetailBusiness
from agent.policy.corpus import corpus
from agent.policy.retrieval import DenseEncoder, Retriever


async def main():
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    fixture = json.loads(Path(os.environ["RETAIL_MCP_FIXTURE"]).read_text(encoding="utf-8"))
    store = Path(os.environ["RETAIL_MCP_STORE"])
    method = os.environ.get("RETAIL_POLICY_METHOD", "bm25")
    encoder = DenseEncoder(os.environ["POLICY_EMBEDDING_PYTHON"], os.environ["POLICY_EMBEDDING_MODEL"], store.parent / "embedding") if method == "dense" else None
    business = RetailBusiness(store, fixture["db"], fixture["principal"], os.environ.get("RETAIL_CONTROL_KEY") or secrets.token_hex(32), Retriever(corpus(), encoder), method)
    server = Server("policyagent-retail-simulation")

    @server.list_tools()
    async def tools():
        return [Tool(**row) for row in business.schemas()]

    @server.call_tool(validate_input=False)
    async def call(name, arguments):
        result = business.call(name, arguments or {})
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]

    try:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    finally:
        if encoder:
            encoder.close()


if __name__ == "__main__":
    asyncio.run(main())
