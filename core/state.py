"""
Global session registry — the orchestrator's source of truth.

All agents read from / write to ConversationState objects held here.
In production this would be replaced by Redis or a distributed store;
for this demo a plain dict is fine since we're single-process.
"""

import uuid
from core.models import ConversationState

# ── In-memory session store (short-term) ─────────────────────────────────────
_sessions: dict[str, ConversationState] = {}


def get_or_create(session_id: str | None = None) -> ConversationState:
    """Return existing session or create a fresh one."""
    if session_id is None:
        session_id = str(uuid.uuid4())[:8]
    if session_id not in _sessions:
        _sessions[session_id] = ConversationState(session_id=session_id)
        print(f"  [STATE] New session: {session_id}")
    return _sessions[session_id]


def get(session_id: str) -> ConversationState | None:
    return _sessions.get(session_id)


def list_sessions() -> list[str]:
    return list(_sessions.keys())
