"""Synchronous bridge to an actual official MCP ClientSession in a dedicated loop."""
import asyncio
import json
from pathlib import Path
import threading

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from contracts.provenance import ROOT


class MCPClient:
    def __init__(self, python, env, log_dir, timeout=40):
        self.timeout, self.ready, self.error = timeout, threading.Event(), None
        self.log = (Path(log_dir) / "mcp.stderr.log").open("a", encoding="utf-8")
        self.parameters = StdioServerParameters(command=str(python), args=["-m", "agent.mcp_retail.server"], env=env, cwd=str(ROOT))
        self.thread = threading.Thread(target=self._thread, daemon=True)
        self.thread.start()
        if not self.ready.wait(timeout) or self.error:
            raise RuntimeError("MCP startup failed: " + str(type(self.error).__name__))

    def _thread(self):
        try:
            asyncio.run(self._run())
        except BaseException as exc:
            self.error = exc
            self.ready.set()

    async def _run(self):
        self.loop, self.stop = asyncio.get_running_loop(), asyncio.Event()
        async with stdio_client(self.parameters, errlog=self.log) as (read, write):
            async with ClientSession(read, write) as session:
                self.session = session
                initialized = await session.initialize()
                self.protocol_version = initialized.protocolVersion
                self.discovered = (await session.list_tools()).model_dump(mode="json")
                self.ready.set()
                await self.stop.wait()

    def call(self, name, arguments):
        future = asyncio.run_coroutine_threadsafe(self.session.call_tool(name, arguments), self.loop)
        try:
            result = future.result(timeout=self.timeout)
        except TimeoutError:
            future.cancel()
            raise TimeoutError("MCP result unknown; never automatically retry a write") from None
        if result.isError:
            return {"content": "MCP tool contract rejected this call", "error": True,
                    "execution_state": "UNKNOWN", "error_code": "MCP_TOOL_ERROR"}
        return json.loads(result.content[0].text)

    def close(self):
        if getattr(self, "loop", None) and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join(timeout=15)
        self.log.close()
