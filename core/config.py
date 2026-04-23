"""
Central configuration for the research agent.
All tuneable parameters live here — no magic numbers scattered across files.
"""

from dataclasses import dataclass


@dataclass
class Config:
    # ── Ollama / LLM ──────────────────────────────────────────────────────────
    ollama_model: str = "llama3.2"          # any model pulled via `ollama pull`
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.3

    # ── Memory / Database ────────────────────────────────────────────────────
    db_path: str = "agent_memory.db"        # SQLite file for long-term memory
    max_thread_workers: int = 2             # ThreadPoolExecutor size for DB ops

    # ── Token Optimizer ───────────────────────────────────────────────────────
    summarize_after_n_messages: int = 6     # compress history at this threshold
    keep_recent_n_messages: int = 3         # always keep last N messages verbatim

    # ── Fetch Agents ─────────────────────────────────────────────────────────
    fetch_timeout_seconds: int = 8          # per-source HTTP timeout
    max_articles_per_source: int = 3

    # ── Subprocess Analysis ───────────────────────────────────────────────────
    subprocess_timeout_seconds: int = 15   # hard kill after this

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_dim: int = 32
    embedding_workers: int = 2              # ProcessPoolExecutor workers


config = Config()
