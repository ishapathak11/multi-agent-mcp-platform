"""
Generic MCP-backed specialist agent.

Each specialist (task manager, notes/knowledge, weather) is the *same*
tool-use loop, parameterized by a system prompt and an allowed tool
subset. Claude decides which MCP tool(s) to call and with what
arguments (native tool_use), we execute them against the real MCP
server, feed results back, and return the specialist's final text plus
a trace of every tool call made (shown in the UI's routing panel and
used by the eval harness).
"""
from dataclasses import dataclass, field

from .llm import client, MODEL
from .mcp_client import MCPToolClient

MAX_TOOL_ITERATIONS = 3


@dataclass
class SpecialistResult:
    text: str
    trace: list[dict] = field(default_factory=list)


SPECIALIST_CONFIG = {
    "task": {
        "system": (
            "You are the Task Manager specialist. Use the available tools to "
            "create, list, or complete tasks based on the user's request. "
            "After acting, summarize what you did in one or two sentences."
        ),
        "allowed_tools": {"add_task", "list_open_tasks", "complete_task"},
    },
    "notes": {
        "system": (
            "You are the Notes/Knowledge specialist. Use the available tools to "
            "save or search notes based on the user's request. "
            "After acting, summarize the result in one or two sentences, "
            "quoting relevant note content if search returned results."
        ),
        "allowed_tools": {"add_note", "search_notes"},
    },
    "weather": {
        "system": (
            "You are the Weather specialist. Use the get_weather tool to answer "
            "the user's question, then summarize the forecast in one sentence."
        ),
        "allowed_tools": {"get_weather"},
    },
    "search": {
        "system": (
            "You are the Web Search specialist. Use the web_search tool to look up "
            "factual or real-world information the user is asking about. This tool "
            "returns general-knowledge instant-answer results, not live prices, "
            "bookings, or breaking news - if the result doesn't actually answer what "
            "was asked, say so plainly and suggest a better source (e.g. a specific "
            "site) rather than guessing or making up numbers."
        ),
        "allowed_tools": {"web_search"},
    },
}


async def _mcp_tools_for(allowed: set[str], mcp_client: MCPToolClient) -> list[dict]:
    all_tools = await mcp_client.list_tools()
    return [
        {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
        for t in all_tools
        if t["name"] in allowed
    ]


async def run_specialist(agent_key: str, user_input: str) -> SpecialistResult:
    config = SPECIALIST_CONFIG[agent_key]
    trace: list[dict] = []

    async with MCPToolClient() as mcp_client:
        tools = await _mcp_tools_for(config["allowed_tools"], mcp_client)

        messages = [{"role": "user", "content": user_input}]
        anthropic = client()

        for _ in range(MAX_TOOL_ITERATIONS):
            resp = anthropic.messages.create(
                model=MODEL,
                max_tokens=500,
                system=config["system"],
                tools=tools,
                messages=messages,
            )

            tool_use_blocks = [b for b in resp.content if b.type == "tool_use"]
            text_blocks = [b.text for b in resp.content if b.type == "text"]

            if not tool_use_blocks:
                return SpecialistResult(text="\n".join(text_blocks).strip(), trace=trace)

            # Record assistant turn (including tool_use) then execute each tool call.
            messages.append({"role": "assistant", "content": resp.content})
            tool_results = []
            for block in tool_use_blocks:
                result = await mcp_client.call_tool(block.name, block.input)
                trace.append({"tool": block.name, "args": block.input, "result": result})
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(result),
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        return SpecialistResult(
            text="Reached max tool-call iterations without a final answer.", trace=trace
        )


async def run_general(user_input: str, history_context: str) -> SpecialistResult:
    """No-tool fallback specialist for general conversation."""
    anthropic = client()
    system = (
        "You are a helpful general-purpose assistant in a multi-agent platform. "
        "Answer directly and concisely. Prior conversation context is provided for continuity.\n\n"
        "This response renders in a compact chat bubble, not a document, so: "
        "no markdown headers (no #, ##, ###); short paragraphs separated by real line breaks; "
        "any bullet points each on their own line starting with '- '; use **bold** sparingly."
    )
    prompt = f"Conversation so far:\n{history_context}\n\nUser: {user_input}"
    resp = anthropic.messages.create(
        model=MODEL, max_tokens=400, system=system, messages=[{"role": "user", "content": prompt}]
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return SpecialistResult(text=text, trace=[])
