"""
Custom MCP server.

Exposes real MCP tools over stdio using the official `mcp` Python SDK
(FastMCP). This is the piece that makes the platform genuinely
"MCP-based" rather than simulated function calling: the agent graph
talks to this process through the standard MCP client/server protocol,
the same way it would talk to Asana, GitHub, or any other MCP server.

Run standalone for debugging:
    python mcp_server/server.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp.server.fastmcp import FastMCP
from data import db

mcp = FastMCP("multi-agent-platform")


# ---------------- Task tools ----------------

@mcp.tool()
def add_task(title: str, priority: str = "medium") -> dict:
    """Create a new task. priority is one of: low, medium, high."""
    return db.add_task(title, priority)


@mcp.tool()
def list_open_tasks() -> list[dict]:
    """List all open (not yet completed) tasks."""
    return db.list_tasks(status="open")


@mcp.tool()
def complete_task(task_id: int) -> dict:
    """Mark a task as done by its id."""
    return db.complete_task(task_id)


# ---------------- Notes / knowledge tools ----------------

@mcp.tool()
def add_note(title: str, content: str) -> dict:
    """Save a note to the knowledge base."""
    return db.add_note(title, content)


@mcp.tool()
def search_notes(query: str) -> list[dict]:
    """Search saved notes by keyword in the title or content."""
    return db.search_notes(query)


# ---------------- Weather tool (deterministic mock, no external API) ----------------

_MOCK_WEATHER = {
    "corpus christi": {"condition": "sunny", "high_f": 94, "low_f": 79},
    "new york": {"condition": "cloudy", "high_f": 72, "low_f": 61},
    "ahmedabad": {"condition": "hot and hazy", "high_f": 102, "low_f": 84},
}


@mcp.tool()
def get_weather(city: str) -> dict:
    """Get today's weather forecast for a city (demo data, deterministic)."""
    key = city.strip().lower()
    if key in _MOCK_WEATHER:
        return {"city": city, **_MOCK_WEATHER[key]}
    # deterministic pseudo-forecast for unknown cities so demos are repeatable
    seed = sum(ord(c) for c in key)
    return {
        "city": city,
        "condition": ["sunny", "partly cloudy", "rainy"][seed % 3],
        "high_f": 70 + (seed % 25),
        "low_f": 50 + (seed % 15),
        "note": "demo data - unrecognized city, forecast generated deterministically",
    }


# ---------------- Web search tool (real external API, no key required) ----------------

@mcp.tool()
def web_search(query: str) -> dict:
    """
    Look up a factual/real-world question using DuckDuckGo's free Instant Answer
    API (no API key required). Best for well-known facts, entities, definitions,
    and concepts. It is NOT a full search engine - it will not return live prices,
    flight availability, or fast-moving real-time data. If nothing useful comes
    back, say so plainly rather than guessing at an answer.
    """
    import json as _json
    import urllib.parse
    import urllib.request

    try:
        params = urllib.parse.urlencode(
            {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}
        )
        url = f"https://api.duckduckgo.com/?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "dispatch-multi-agent-demo/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = _json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"query": query, "error": f"search request failed: {e}"}

    abstract = data.get("AbstractText") or ""
    heading = data.get("Heading") or ""
    related = [
        {"text": t.get("Text"), "url": t.get("FirstURL")}
        for t in data.get("RelatedTopics", [])
        if isinstance(t, dict) and t.get("Text")
    ][:3]

    if not abstract and not related:
        return {
            "query": query,
            "result": (
                "No instant answer found. This tool works best for well-known facts "
                "and entities, not live pricing, bookings, or breaking news."
            ),
        }

    return {"query": query, "heading": heading, "summary": abstract, "related": related}


if __name__ == "__main__":
    mcp.run(transport="stdio")
