"""
╔══════════════════════════════════════════════════════════════╗
║  CONCURRENCY PATTERN #3b — ProcessPoolExecutor              ║
╠══════════════════════════════════════════════════════════════╣
║  WHY HERE:                                                   ║
║  Embedding generation is CPU-BOUND — it involves matrix      ║
║  multiplications that peg the CPU at 100%.                   ║
║                                                              ║
║  Python's GIL (Global Interpreter Lock) means only ONE       ║
║  thread executes Python bytecode at a time. For CPU work     ║
║  this means threads give you concurrency but not true         ║
║  parallelism — they still take turns on one core.            ║
║                                                              ║
║  ProcessPoolExecutor spawns SEPARATE Python interpreters,    ║
║  each with their own GIL. numpy operations in worker 1       ║
║  run truly in parallel with the event loop in the main       ║
║  process.                                                    ║
║                                                              ║
║  loop.run_in_executor() bridges the sync process pool into   ║
║  the async world — the event loop awaits the Future without  ║
║  freezing.                                                   ║
║                                                              ║
║  NOTE: The worker function MUST be a top-level module        ║
║  function (not a lambda/closure) so it can be pickled and    ║
║  sent to the worker process on "spawn" start method (macOS). ║
╚══════════════════════════════════════════════════════════════╝
"""

import asyncio
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from core.config import config


# ── Worker function — runs in a SEPARATE PROCESS ─────────────────────────────
# Must be at module level for pickling (required by "spawn" start method).

def _compute_embeddings(texts: list[str]) -> list[list[float]]:
    """
    CPU-bound embedding computation. Runs inside a worker process.

    In production: replace with a real model, e.g.
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode(texts).tolist()

    Here we use deterministic hash-based vectors for a self-contained demo.
    """
    dim = config.embedding_dim
    embeddings = []

    for text in texts:
        vec = np.zeros(dim, dtype=np.float32)
        words = text.lower().split()
        for i, word in enumerate(words[:dim]):
            # Stable pseudo-random projection across interpreter processes.
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, byteorder="big") % 1_000_000
            vec[i % dim] += (h / 1_000_000) - 0.5

        # L2 normalise
        norm = np.linalg.norm(vec) + 1e-8
        embeddings.append((vec / norm).tolist())

    return embeddings


# ── Public async interface ────────────────────────────────────────────────────

async def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Dispatch CPU-bound embedding work to a process pool.

    The event loop is free while the worker processes are crunching numbers.
    Other agents (DB writes, API calls) continue uninterrupted.
    """
    if not texts:
        return []

    print(f"  [PROCESS] embedding_agent → computing {len(texts)} embeddings "
          f"(dim={config.embedding_dim}) in process pool")

    loop = asyncio.get_event_loop()
    with ProcessPoolExecutor(max_workers=config.embedding_workers) as pool:
        embeddings = await loop.run_in_executor(pool, _compute_embeddings, texts)

    print(f"  [PROCESS] embedding_agent → done "
          f"({len(embeddings)} × {len(embeddings[0])} vectors)")
    return embeddings


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Dot product of two pre-normalised vectors = cosine similarity."""
    a = np.array(v1, dtype=np.float32)
    b = np.array(v2, dtype=np.float32)
    return float(np.dot(a, b))


def find_most_relevant(
    query_embedding: list[float],
    article_embeddings: list[list[float]],
    top_k: int = 3,
) -> list[int]:
    """Return indices of the top-k most similar articles to the query."""
    scores = [
        (i, cosine_similarity(query_embedding, emb))
        for i, emb in enumerate(article_embeddings)
    ]
    scores.sort(key=lambda x: x[1], reverse=True)
    return [i for i, _ in scores[:top_k]]
