"""
FastAPI app: chat endpoint + static UI.

Run with:
    uvicorn app.main:app --reload --port 8000
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.graph import run_turn
from data import db

app = FastAPI(title="Multi-Agent MCP Platform")

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str
    route: str
    trace: list[dict]


def format_history(session_id: str, limit: int = 8) -> str:
    history = db.get_history(session_id, limit=limit)
    if not history:
        return "(no prior messages)"
    lines = []
    for h in history:
        speaker = "User" if h["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {h['content']}")
    return "\n".join(lines)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    history_context = format_history(req.session_id)
    db.add_message(req.session_id, "user", req.message)

    result = await run_turn(req.message, history_context=history_context)

    reply = result.get("final", "Sorry, something went wrong.")
    route = result.get("route", "general")
    trace = result.get("trace", [])

    db.add_message(req.session_id, "assistant", reply, agent=route)

    return ChatResponse(reply=reply, route=route, trace=trace)


@app.get("/history/{session_id}")
def history(session_id: str):
    return db.get_history(session_id, limit=50)
