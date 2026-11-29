"""
╔══════════════════════════════════════════════════════════════╗
║  CONCURRENCY PATTERN #2 — threading (via ThreadPoolExecutor) ║
╠══════════════════════════════════════════════════════════════╣
║  WHY HERE:                                                   ║
║  sqlite3 is a SYNCHRONOUS library. It has no async API.      ║
║  Calling conn.execute() directly inside an async function    ║
║  blocks the entire event loop — freezing all other agents    ║
║  while the disk write completes.                             ║
║                                                              ║
║  The fix: push sqlite3 calls into a ThreadPoolExecutor.      ║
║  loop.run_in_executor() wraps the blocking call in a         ║
║  Future the event loop can await without freezing.           ║
║                                                              ║
║  WHY NOT PROCESS:                                            ║
║  DB writes are I/O, not CPU. A separate process would add    ║
║  serialization overhead for no gain. The GIL releases        ║
║  during file I/O, so threads work correctly here.            ║
║                                                              ║
║  MEMORY ARCHITECTURE:                                        ║
║  Short-term  → ConversationState in RAM (instant access)     ║
║  Long-term   → SQLite on disk (persists across restarts)     ║
║  Sync        → fire-and-forget thread write after each turn  ║
╚══════════════════════════════════════════════════════════════╝
"""

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from core.config import config
from core.models import Article, ConversationState, Message

# One shared executor for all DB operations in the process.
# A single worker preserves the order of queued snapshots for a session.
_db_executor = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="memory-agent",
)
_pending_saves: set[asyncio.Task] = set()


# ── Synchronous DB helpers (run INSIDE threads, never on event loop) ─────────


def _init_db(db_path: str) -> None:
    """Create tables if they don't exist. Called once at startup."""
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id  TEXT PRIMARY KEY,
            summary     TEXT DEFAULT '',
            updated_at  TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT,
            role        TEXT,
            content     TEXT,
            timestamp   TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS articles (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT,
            source      TEXT,
            title       TEXT,
            content     TEXT,
            url         TEXT,
            relevance   REAL
        )
    """)
    conn.commit()
    conn.close()


def _snapshot_state(state: ConversationState) -> dict[str, Any]:
    """Copy mutable conversation state before handing work to a thread."""
    return {
        "session_id": state.session_id,
        "summary": state.summary,
        "messages": [
            (message.role, message.content, message.timestamp.isoformat())
            for message in state.messages
        ],
        "articles": [
            (
                article.source,
                article.title,
                article.content,
                article.url,
                article.relevance,
            )
            for article in state.articles
        ],
    }


def _save_state_sync(snapshot: dict[str, Any], db_path: str) -> None:
    """Persist a consistent full snapshot in one SQLite transaction."""
    conn = sqlite3.connect(db_path)
    try:
        session_id = snapshot["session_id"]
        conn.execute(
            """
            INSERT INTO sessions (session_id, summary, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                summary = excluded.summary,
                updated_at = excluded.updated_at
        """,
            (session_id, snapshot["summary"], datetime.now().isoformat()),
        )

        # Replace the session's message snapshot. This also handles history
        # compaction, where the in-memory list intentionally becomes shorter.
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.executemany(
            """
            INSERT INTO messages (session_id, role, content, timestamp)
            VALUES (?, ?, ?, ?)
        """,
            [
                (session_id, role, content, timestamp)
                for role, content, timestamp in snapshot["messages"]
            ],
        )

        conn.execute("DELETE FROM articles WHERE session_id = ?", (session_id,))
        conn.executemany(
            """
            INSERT INTO articles (session_id, source, title, content, url, relevance)
            VALUES (?, ?, ?, ?, ?, ?)
        """,
            [
                (session_id, source, title, content, url, relevance)
                for source, title, content, url, relevance in snapshot["articles"]
            ],
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _load_state_sync(session_id: str, db_path: str) -> dict | None:
    """
    Reconstruct session data from SQLite.
    Returns raw dict — deserialization happens back in async code.
    """
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT summary FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not row:
            return None

        messages = conn.execute(
            "SELECT role, content, timestamp FROM messages "
            "WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()

        articles = conn.execute(
            "SELECT source, title, content, url, relevance FROM articles "
            "WHERE session_id = ?",
            (session_id,),
        ).fetchall()

        return {
            "summary": row[0],
            "messages": [
                {"role": r, "content": c, "timestamp": t} for r, c, t in messages
            ],
            "articles": [
                {"source": s, "title": t, "content": c, "url": u, "relevance": rel}
                for s, t, c, u, rel in articles
            ],
        }
    finally:
        conn.close()


# ── Public async interface (called from the orchestrator) ─────────────────────


async def init_db() -> None:
    """Initialise the database schema (called once at startup)."""
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(_db_executor, _init_db, config.db_path)
    print(f"  [THREAD] memory_agent → DB initialised at '{config.db_path}'")


async def _persist_snapshot(snapshot: dict[str, Any]) -> None:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(_db_executor, _save_state_sync, snapshot, config.db_path)
    print(
        f"  [THREAD] memory_agent → synced session '{snapshot['session_id']}' "
        f"({len(snapshot['messages'])} msgs, {len(snapshot['articles'])} articles)"
    )


async def save_state(state: ConversationState) -> None:
    """Persist a stable snapshot without blocking the event loop."""
    await _persist_snapshot(_snapshot_state(state))


def _on_save_done(task: asyncio.Task) -> None:
    _pending_saves.discard(task)
    if not task.cancelled() and task.exception() is not None:
        print(f"  [THREAD] memory_agent → background save failed: {task.exception()}")


def schedule_save_state(state: ConversationState) -> asyncio.Task:
    """Schedule and track a background save so shutdown can flush it."""
    # Snapshot synchronously so later mutations cannot leak into this save.
    task = asyncio.create_task(_persist_snapshot(_snapshot_state(state)))
    _pending_saves.add(task)
    task.add_done_callback(_on_save_done)
    return task


async def flush_pending_saves() -> None:
    """Wait for all scheduled persistence operations to finish."""
    while _pending_saves:
        await asyncio.gather(*tuple(_pending_saves))


async def load_state(session_id: str, state: ConversationState) -> None:
    """
    Restore a session from long-term storage into the in-memory state object.
    Used when a user reconnects with a known session_id.
    """
    loop = asyncio.get_running_loop()
    data = await loop.run_in_executor(
        _db_executor, _load_state_sync, session_id, config.db_path
    )
    if data is None:
        print(f"  [THREAD] memory_agent → no saved data for '{session_id}'")
        return

    state.summary = data["summary"]
    state.messages = [
        Message(
            role=m["role"],
            content=m["content"],
            timestamp=datetime.fromisoformat(m["timestamp"]),
        )
        for m in data["messages"]
    ]
    state.articles = [Article.from_dict(a) for a in data["articles"]]
    print(
        f"  [THREAD] memory_agent → restored '{session_id}' "
        f"({len(state.messages)} msgs)"
    )
