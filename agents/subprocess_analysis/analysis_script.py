"""
analysis_script.py — runs INSIDE a subprocess (isolated from the main process).

Protocol:
  stdin  → JSON array of article dicts
  stdout → JSON object with analysis results
  stderr → error messages (if any)

Why a separate script instead of just a function?
  1. Complete isolation — a crash here doesn't take down the orchestrator.
  2. Hard timeout is enforceable (the parent can kill the process).
  3. In production you can replace this with untrusted / LLM-generated code
     without risking the main process.
  4. Could run under a different Python environment or resource limits (ulimit).
"""

import json
import sys
from collections import Counter
from statistics import mean, stdev


def analyse(articles: list[dict]) -> dict:
    if not articles:
        return {"error": "No articles provided"}

    # ── Per-source stats ──────────────────────────────────────────────────────
    by_source: dict[str, list[float]] = {}
    for a in articles:
        by_source.setdefault(a["source"], []).append(a["relevance"])

    source_stats = {
        src: {
            "count": len(scores),
            "avg_relevance": round(mean(scores), 3),
        }
        for src, scores in by_source.items()
    }

    # ── Top articles by relevance ─────────────────────────────────────────────
    sorted_articles = sorted(articles, key=lambda x: x["relevance"], reverse=True)
    top_articles = [
        {"title": a["title"], "source": a["source"], "relevance": a["relevance"]}
        for a in sorted_articles[:3]
    ]

    # ── Keyword frequency across all content ─────────────────────────────────
    STOPWORDS = {
        "the", "and", "for", "this", "that", "with", "from", "have",
        "been", "will", "are", "was", "its", "also", "their", "into",
    }
    all_text = " ".join(
        f"{a['title']} {a['content']}" for a in articles
    ).lower()
    words = [
        w.strip(".,!?;:'\"()[]")
        for w in all_text.split()
        if len(w) > 4 and w not in STOPWORDS
    ]
    keyword_freq = Counter(words).most_common(10)

    # ── Overall metrics ───────────────────────────────────────────────────────
    all_scores = [a["relevance"] for a in articles]
    overall = {
        "count": len(articles),
        "avg_relevance": round(mean(all_scores), 3),
        "std_relevance": round(stdev(all_scores), 3) if len(all_scores) > 1 else 0.0,
    }

    return {
        "overall": overall,
        "by_source": source_stats,
        "top_articles": top_articles,
        "top_keywords": keyword_freq,
    }


if __name__ == "__main__":
    try:
        raw = sys.stdin.read()
        articles = json.loads(raw)
        result = analyse(articles)
        print(json.dumps(result))          # stdout → parent process reads this
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(1)
