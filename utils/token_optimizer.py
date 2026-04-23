"""
Token optimizer — keeps conversation history from growing unbounded.

Strategy:
  - After every N messages, compress older turns into a rolling summary
    using the LLM.
  - Always keep the last `keep_recent` messages verbatim (recency matters).
  - The summary is stored both in short-term state (RAM) and synced to
    long-term memory (SQLite via the thread-based memory agent).

Concurrency:
  - The summarization LLM call is async (awaited directly).
  - The subsequent DB sync is fire-and-forget (asyncio.create_task).
  - No blocking of the event loop at any point.
"""

import asyncio
from typing import TYPE_CHECKING

from core.config import config
from core.models import ConversationState, Message

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama


async def maybe_summarize(
    state: ConversationState,
    llm: "ChatOllama",
) -> bool:
    """
    Check if history exceeds the threshold; summarize if so.

    Returns True if summarization was performed, False otherwise.
    Called after every assistant response.
    """
    threshold = config.summarize_after_n_messages
    keep = config.keep_recent_n_messages

    if len(state.messages) < threshold:
        return False

    # Split: messages to compress vs. messages to keep verbatim
    to_compress = state.messages[:-keep]
    to_keep = state.messages[-keep:]

    if not to_compress:
        return False

    print(f"\n  [TOKEN OPT] Summarizing {len(to_compress)} messages "
          f"(keeping last {keep} verbatim)...")

    # Format the old messages for the LLM
    history_text = "\n".join(
        f"{m.role.upper()}: {m.content}" for m in to_compress
    )

    # Prepend existing summary if we have one
    if state.summary:
        history_text = (
            f"[Previous summary]: {state.summary}\n\n"
            f"[New messages to add]:\n{history_text}"
        )

    from langchain_core.messages import HumanMessage, SystemMessage

    prompt = [
        SystemMessage(content=(
            "You are a conversation summarizer. "
            "Produce a concise but complete summary of the conversation below. "
            "Preserve key facts, decisions, and context. "
            "Write in third person, past tense. "
            "Maximum 150 words."
        )),
        HumanMessage(content=history_text),
    ]

    try:
        response = await llm.ainvoke(prompt)
        new_summary = response.content.strip()
    except Exception as exc:
        print(f"  [TOKEN OPT] Summarization failed: {exc}")
        return False

    # Update in-memory state
    state.summary = new_summary
    state.messages = list(to_keep)

    print(f"  [TOKEN OPT] Done — history compressed to summary + "
          f"{len(state.messages)} recent messages")
    print(f"  [TOKEN OPT] Summary: {new_summary[:120]}...")

    # Fire-and-forget DB sync (threading handled inside memory_agent)
    from agents.threaded_memory.memory_agent import save_state
    asyncio.create_task(save_state(state))

    return True


def build_history_context(state: ConversationState) -> str:
    """
    Format the conversation history for injection into the synthesis prompt.
    Combines the rolling summary with recent verbatim messages.
    """
    parts = []

    if state.summary:
        parts.append(f"[Conversation summary so far]:\n{state.summary}")

    if state.messages:
        recent = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in state.messages[-4:]
        )
        parts.append(f"[Recent messages]:\n{recent}")

    return "\n\n".join(parts) if parts else "No prior conversation."
