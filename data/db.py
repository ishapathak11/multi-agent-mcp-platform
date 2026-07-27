"""
Shared SQLite data layer.

Used by:
  - mcp_server/server.py  (tasks + notes tools)
  - app/main.py           (conversation memory)

Kept dependency-free (stdlib sqlite3 only) so the MCP server process
and the FastAPI process can both import it without extra install steps.
"""
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).parent / "platform.db"


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                priority TEXT NOT NULL DEFAULT 'medium',
                status TEXT NOT NULL DEFAULT 'open',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                agent TEXT,
                created_at REAL NOT NULL
            );
            """
        )


# ---------------- Tasks ----------------

def add_task(title: str, priority: str = "medium") -> dict:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO tasks (title, priority, status, created_at) VALUES (?, ?, 'open', ?)",
            (title, priority, time.time()),
        )
        return {"id": cur.lastrowid, "title": title, "priority": priority, "status": "open"}


def list_tasks(status: str = "open") -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, priority, status FROM tasks WHERE status = ? ORDER BY id DESC",
            (status,),
        ).fetchall()
        return [dict(r) for r in rows]


def complete_task(task_id: int) -> dict:
    with get_conn() as conn:
        conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (task_id,))
        row = conn.execute("SELECT id, title, status FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return dict(row) if row else {"error": f"no task with id {task_id}"}


# ---------------- Notes ----------------

def add_note(title: str, content: str) -> dict:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO notes (title, content, created_at) VALUES (?, ?, ?)",
            (title, content, time.time()),
        )
        return {"id": cur.lastrowid, "title": title}


def search_notes(query: str) -> list[dict]:
    like = f"%{query}%"
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, content FROM notes WHERE title LIKE ? OR content LIKE ? ORDER BY id DESC",
            (like, like),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------- Conversation memory ----------------

def add_message(session_id: str, role: str, content: str, agent: str | None = None):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, agent, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, agent, time.time()),
        )


def get_history(session_id: str, limit: int = 20) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT role, content, agent, created_at FROM messages "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]


init_db()
