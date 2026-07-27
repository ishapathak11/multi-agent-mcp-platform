"""
Thin MCP client wrapper around the official SDK's stdio_client.

Each call spins up (or reuses) a connection to mcp_server/server.py as a
subprocess and speaks the real MCP protocol to it - list_tools / call_tool -
rather than calling Python functions directly. This is what a production
agent talking to Asana/GitHub/Slack MCP servers would look like structurally;
here the server just happens to be one we wrote ourselves.
"""
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = str(Path(__file__).parent.parent / "mcp_server" / "server.py")


class MCPToolClient:
    """Opens one stdio connection to the MCP server and reuses it."""

    def __init__(self):
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def __aenter__(self):
        self._stack = AsyncExitStack()
        params = StdioServerParameters(command=sys.executable, args=[SERVER_SCRIPT])
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()
        return self

    async def __aexit__(self, *exc):
        if self._stack:
            await self._stack.aclose()

    async def list_tools(self) -> list[dict]:
        result = await self._session.list_tools()
        return [
            {"name": t.name, "description": t.description, "input_schema": t.inputSchema}
            for t in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict):
        result = await self._session.call_tool(name, arguments=arguments)
        texts = [block.text for block in result.content if getattr(block, "text", None)]

        # FastMCP serializes each item of a returned list as its own text block
        # (rather than one JSON array), so parse block-by-block and only fall
        # back to raw text if a block truly isn't JSON.
        parsed = []
        for t in texts:
            try:
                parsed.append(json.loads(t))
            except json.JSONDecodeError:
                parsed.append(t)

        if len(parsed) == 0:
            return None
        if len(parsed) == 1:
            return parsed[0]
        return parsed
