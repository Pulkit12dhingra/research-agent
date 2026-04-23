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
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from core.config import config
from core.models import Article, ConversationState, Message

# One shared executor for all DB operations in the process.
_db_executor = ThreadPoolExecutor(
    max_workers=config.max_thread_workers,
    thread_name_prefix="memory-agent",
)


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


def _save_state_sync(state: ConversationState, db_path: str) -> None:
    """
    Persist the full ConversationState to SQLite.
    This is the SYNC function that runs in a worker thread.
    """
    conn = sqlite3.connect(db_path)
    try:
        # Upsert session summary
        conn.execute("""
            INSERT INTO sessions (session_id, summary, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                summary    = excluded.summary,
                updated_at = excluded.updated_at
        """, (state.session_id, state.summary, datetime.now().isoformat()))

        # Save all messages (append-only — skip already persisted ones)
        existing = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ?",
            (state.session_id,),
        ).fetchone()[0]

        new_messages = state.messages[existing:]
        conn.executemany("""
            INSERT INTO messages (session_id, role, content, timestamp)
            VALUES (?, ?, ?, ?)
        """, [
            (state.session_id, m.role, m.content, m.timestamp.isoformat())
            for m in new_messages
        ])

        # Save articles (replace all for this session)
        conn.execute("DELETE FROM articles WHERE session_id = ?", (state.session_id,))
        conn.executemany("""
            INSERT INTO articles (session_id, source, title, content, url, relevance)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [
            (state.session_id, a.source, a.title, a.content, a.url, a.relevance)
            for a in state.articles
        ])

        conn.commit()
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
            "SELECT role, content, timestamp FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()

        articles = conn.execute(
            "SELECT source, title, content, url, relevance FROM articles WHERE session_id = ?",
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
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(_db_executor, _init_db, config.db_path)
    print(f"  [THREAD] memory_agent → DB initialised at '{config.db_path}'")


async def save_state(state: ConversationState) -> None:
    """
    Fire-and-forget state sync to SQLite.

    Uses asyncio.create_task() so the caller doesn't wait for the write.
    The write runs in a thread — the event loop stays unblocked.
    """
    loop = asyncio.get_event_loop()

    async def _do_save():
        await loop.run_in_executor(_db_executor, _save_state_sync, state, config.db_path)
        print(f"  [THREAD] memory_agent → synced session '{state.session_id}' "
              f"({len(state.messages)} msgs, {len(state.articles)} articles)")

    # Non-blocking: create a background task and return immediately
    asyncio.create_task(_do_save())


async def load_state(session_id: str, state: ConversationState) -> None:
    """
    Restore a session from long-term storage into the in-memory state object.
    Used when a user reconnects with a known session_id.
    """
    loop = asyncio.get_event_loop()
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
    print(f"  [THREAD] memory_agent → restored '{session_id}' "
          f"({len(state.messages)} msgs)")
