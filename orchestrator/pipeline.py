"""
Orchestrator — the brain of the system.

Coordinates all agents and utilities using LangChain + Ollama:

  LLM calls (LangChain / ChatOllama):
    1. extract_topics  — parse the user's question into search keywords
    2. synthesize      — generate the final answer from all gathered context

  Agent execution (asyncio.gather — all run in parallel):
    ├── fetch_agent        (asyncio      — Wikipedia + HackerNews)
    ├── memory_agent       (threading    — SQLite read/write)
    ├── analysis_agent     (subprocess   — isolated stats computation)
    └── embedding_agent    (ProcessPool  — CPU-bound vector generation)

  Post-processing:
    - Token optimizer checks if history needs compression
    - Memory agent syncs new state to SQLite (fire-and-forget thread)
"""

import asyncio
import time
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from agents.async_fetch.fetch_agent import run_fetch_agents
from agents.subprocess_analysis.analysis_agent import run_analysis
from agents.threaded_memory.memory_agent import load_state, save_state
from core.config import config
from core.models import ConversationState, Message
from utils.embeddings import find_most_relevant, generate_embeddings
from utils.token_optimizer import build_history_context, maybe_summarize


class ResearchPipeline:
    """
    Stateless pipeline — all state lives in ConversationState objects.
    One instance can serve multiple sessions concurrently.
    """

    def __init__(self) -> None:
        self.llm = ChatOllama(
            model=config.ollama_model,
            base_url=config.ollama_base_url,
            temperature=config.llm_temperature,
        )

        # ── Chain 1: Topic extraction ─────────────────────────────────────────
        # Turns the user's question into 1-3 search keywords for the fetch agents.
        self._topic_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Extract 1-3 concise search keywords from the user's question. "
             "Return ONLY a comma-separated list — no explanation, no numbering. "
             "Example: 'transformer architecture, attention mechanism'"),
            ("human", "{question}"),
        ])
        self._topic_chain = self._topic_prompt | self.llm | StrOutputParser()

        # ── Chain 2: Answer synthesis ─────────────────────────────────────────
        # Combines fetched context + conversation history → final answer.
        self._synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a research assistant. Answer the user's question using "
             "the provided source context. Be accurate, concise, and cite sources "
             "where relevant. If the context is insufficient, say so honestly."),
            ("human",
             "Question: {question}\n\n"
             "--- Source Context ---\n{context}\n\n"
             "--- Conversation History ---\n{history}\n\n"
             "--- Analysis Report ---\n{analysis}\n\n"
             "Provide a clear, well-structured answer:"),
        ])
        self._synthesis_chain = (
            self._synthesis_prompt | self.llm | StrOutputParser()
        )

    # ── Public interface ──────────────────────────────────────────────────────

    async def run(self, question: str, state: ConversationState) -> str:
        """
        Full pipeline for one user turn.

        Returns the assistant's answer as a string.
        Updates `state` in-place (messages, articles, embeddings).
        """
        t_start = time.time()
        print(f"\n{'═'*60}")
        print(f"  ORCHESTRATOR: processing question")
        print(f"  Session: {state.session_id}")
        print(f"{'═'*60}")

        # ── Record user message ───────────────────────────────────────────────
        state.messages.append(Message(role="user", content=question))

        # ── Step 1: Extract search topics (sequential — needed first) ─────────
        print("\n[Step 1] Extracting search topics via LLM...")
        try:
            topics_raw = await self._topic_chain.ainvoke({"question": question})
            topics = [t.strip() for t in topics_raw.split(",") if t.strip()]
        except Exception as exc:
            print(f"  LLM topic extraction failed ({exc}), using question as-is")
            topics = [question[:60]]

        primary_topic = topics[0]
        print(f"  Topics: {topics}")

        # ── Step 2: Parallel agent execution ─────────────────────────────────
        # fetch + analysis + embedding all start simultaneously.
        # Memory load also runs in parallel (retrieves prior session data).
        print(f"\n[Step 2] Launching all agents in parallel...")
        t2 = time.time()

        (articles, analysis, embeddings, _) = await asyncio.gather(
            run_fetch_agents(primary_topic),
            # Analysis uses previously cached articles if fetch hasn't finished yet;
            # in practice gather waits for all, so we pass a placeholder and
            # re-run after articles arrive. For clarity we run it after.
            _noop_analysis(),                       # placeholder — see Step 2b
            _noop_embeddings(),                     # placeholder — see Step 2b
            load_state(state.session_id, state),    # restore long-term memory
        )

        # ── Step 2b: Analysis + Embedding now that we have fresh articles ─────
        print(f"\n[Step 2b] Running analysis + embedding on fetched articles...")
        analysis, embeddings = await asyncio.gather(
            run_analysis(articles),
            generate_embeddings([f"{a.title} {a.content}" for a in articles]),
        )

        print(f"\n  All agents finished in {time.time() - t2:.2f}s")

        # ── Step 3: Update in-memory state ────────────────────────────────────
        state.articles = articles
        state.embeddings = embeddings
        state.last_analysis = analysis

        # ── Step 4: Retrieve most relevant articles via embedding similarity ──
        print("\n[Step 3] Selecting most relevant context...")
        if embeddings:
            # Embed the question itself for retrieval
            q_embeddings = await generate_embeddings([question])
            top_indices = find_most_relevant(q_embeddings[0], embeddings, top_k=4)
            relevant_articles = [articles[i] for i in top_indices if i < len(articles)]
        else:
            relevant_articles = articles[:4]

        context_text = _format_context(relevant_articles)
        history_text = build_history_context(state)
        analysis_text = analysis.summary_text() if analysis else "No analysis available."

        # ── Step 5: Synthesize answer with LLM ───────────────────────────────
        print("\n[Step 4] Synthesizing answer via LLM...")
        try:
            answer = await self._synthesis_chain.ainvoke({
                "question": question,
                "context": context_text,
                "history": history_text,
                "analysis": analysis_text,
            })
        except Exception as exc:
            answer = (
                f"[LLM unavailable: {exc}]\n\n"
                f"Based on fetched sources:\n{context_text[:600]}"
            )

        # ── Step 6: Record answer + async side-effects ────────────────────────
        state.messages.append(Message(role="assistant", content=answer))

        # Token optimization — runs in background if threshold exceeded
        asyncio.create_task(maybe_summarize(state, self.llm))

        # Persist to long-term memory — fire-and-forget thread
        asyncio.create_task(save_state(state))

        elapsed = time.time() - t_start
        print(f"\n{'─'*60}")
        print(f"  Pipeline complete in {elapsed:.2f}s | "
              f"{len(articles)} articles | "
              f"{len(state.messages)} total messages")
        print(f"{'─'*60}\n")

        return answer


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _noop_analysis():
    """Placeholder coroutine used in the first gather() call."""
    return None


async def _noop_embeddings():
    """Placeholder coroutine used in the first gather() call."""
    return []


def _format_context(articles) -> str:
    """Format retrieved articles into a readable context block."""
    if not articles:
        return "No relevant sources found."
    parts = []
    for i, a in enumerate(articles, 1):
        parts.append(
            f"[{i}] {a.source} — {a.title}\n"
            f"    {a.content[:300].strip()}\n"
            f"    URL: {a.url}"
        )
    return "\n\n".join(parts)
