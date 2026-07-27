# Dispatch — Multi-Agent Platform with Real MCP Tools

A multi-agent assistant where a router agent classifies each request and hands it to
a specialist agent (Task Manager, Notes, Weather, or Web Search). Specialists call tools
through a **real custom MCP server** over the standard MCP stdio protocol — not
simulated function calling. Includes session memory, a live routing-trace UI, and an
eval harness that scores routing accuracy and answer quality.

## Architecture

```
                       ┌────────────┐
   user message  ───▶  │   Router   │  (Claude call → one of: task/notes/weather/search/general)
                       └─────┬──────┘
                             │
        ┌───────────┬────────┼────────┬────────────┬────────────┐
        ▼           ▼        ▼        ▼            ▼            ▼
   ┌─────────┐ ┌──────────┐ ┌──────────┐    ┌─────────────┐ ┌──────────┐
   │  Task   │ │  Notes   │ │  Search  │    │   Weather   │ │ General  │
   │  Agent  │ │  Agent   │ │  Agent   │    │    Agent    │ │  Agent   │
   └────┬────┘ └────┬─────┘ └────┬─────┘    └──────┬──────┘ └────┬─────┘
        │ MCP tool calls (stdio) │                 │              │ (no tools)
        ▼            ▼           ▼                 ▼              │
   ┌─────────────────────────────────────────────────────┐        │
   │              Custom MCP Server (server.py)          │        │
   │  add_task · list_open_tasks · complete_task          │        │
   │  add_note · search_notes                             │        │
   │  get_weather · web_search (DuckDuckGo, no key needed) │        │
   └──────────────────┬────────────────────────────────────┘        │
                       ▼                                             │
                 SQLite (tasks, notes)                                │
        └───────────────┬─────────────────────────────────────────┘
                         ▼
                  ┌─────────────┐
                  │ Synthesizer │  → final reply (+ conversation memory)
                  └─────────────┘
```

Orchestration is a [LangGraph](https://github.com/langchain-ai/langgraph) `StateGraph`
(`agent/graph.py`). Each specialist run is a genuine Claude **tool-use loop** against
tools discovered live from the MCP server via `list_tools()` — the model decides which
tool to call and with what arguments (`agent/specialists.py`).

## Project layout

```
mcp_server/server.py     Custom MCP server (FastMCP) — the tools agents can call
agent/mcp_client.py       Stdio MCP client wrapper
agent/llm.py              Anthropic API wrapper
agent/specialists.py      Generic MCP-backed tool-use loop, per specialist config
agent/graph.py            LangGraph router → specialist → synthesizer orchestration
data/db.py                SQLite: tasks, notes, conversation memory
app/main.py               FastAPI app (/chat, /history/{session_id})
app/static/index.html     Chat UI with live routing-trace panel
eval/eval_harness.py      Batch eval: routing accuracy + LLM-judged answer quality
```

## Setup (5 minutes)

```bash
cd multi_agent_platform
pip install -r requirements.txt --break-system-packages   # or use a venv
cp .env.example .env
# edit .env and add your ANTHROPIC_API_KEY
```

## Run the app

```bash
uvicorn app.main:app --reload --port 8000
```
Open http://localhost:8000 — try:
- "Add a task to review the Q3 report, high priority"
- "What tasks do I have open?"
- "Save a note titled 'RAG tips' about hybrid search and rerankers"
- "What's the weather in Corpus Christi?"
- "Who is Marie Curie?" (routes to the Web Search specialist — a real, keyless DuckDuckGo lookup)

Watch the right-hand panel: it shows which agent handled the request and the exact
MCP tool calls (name + arguments) made to satisfy it.

## Run the eval harness

```bash
python -m eval.eval_harness
```
Runs 8 test cases through the full graph, checks router accuracy against expected
labels, and uses Claude as a judge to score each final reply 1-5. Prints a summary
and writes `eval/eval_log.jsonl` with full per-case detail (useful for a demo screenshot
or a "measured X% routing accuracy" resume line, backed by an actual run).

## Extending it

- **Add a real MCP server**: swap or add another `StdioServerParameters` target in
  `agent/mcp_client.py` (e.g. a public GitHub or Slack MCP server) and give a new
  specialist access to it in `agent/specialists.py`.
- **Add memory-aware routing**: pass `history_context` into the router prompt so
  follow-ups ("mark it done") resolve correctly.
- **Swap in LangSmith tracing**: set `LANGCHAIN_TRACING_V2=true` and the relevant env
  vars — LangGraph will emit traces automatically.
- **Containerize**: the app has no external state beyond `data/platform.db`, so a
  single `Dockerfile` + `docker-compose.yml` running `uvicorn` is enough for a demo
  deployment.

## What this demonstrates (for interviews / resume framing)

- Multi-agent orchestration with LangGraph (router + specialists + synthesizer)
- Real MCP protocol usage — building **and** consuming an MCP server, not mocking it
- Claude native tool-use loops grounded in live tool discovery
- Session memory and conversational continuity
- A working eval harness (routing accuracy + LLM-as-judge quality scoring) — the
  difference between "I built an agent" and "I built and measured an agent"
