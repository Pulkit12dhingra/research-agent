"""
╔══════════════════════════════════════════════════════════════╗
║  CONCURRENCY PATTERN #1 — asyncio                           ║
╠══════════════════════════════════════════════════════════════╣
║  WHY HERE:                                                   ║
║  Fetching from multiple APIs is pure network I/O. The CPU    ║
║  is idle while waiting for bytes over the wire. asyncio      ║
║  fires all requests simultaneously; the event loop switches  ║
║  between them whenever one is waiting. Total wall time =     ║
║  slowest source, not sum of all sources.                     ║
║                                                              ║
║  WHY NOT THREADS:                                            ║
║  aiohttp is async-native. Using threads for I/O adds         ║
║  overhead (OS context switches, memory per thread) with no   ║
║  benefit when the library already supports await.            ║
║                                                              ║
║  SOURCES:                                                    ║
║  1. Wikipedia Summary API  (exact topic page)                ║
║  2. Wikipedia Search API   (related articles)                ║
║  3. HackerNews Algolia API (community discussion)            ║
╚══════════════════════════════════════════════════════════════╝
"""

import asyncio
import ssl

import aiohttp
import certifi

from core.config import config
from core.models import Article


# ── Source URL templates ──────────────────────────────────────────────────────

WIKIPEDIA_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{query}"
WIKIPEDIA_SEARCH = (
    "https://en.wikipedia.org/w/api.php"
    "?action=query&list=search&srsearch={query}&format=json&srlimit=3"
)
HACKERNEWS_SEARCH = (
    "https://hn.algolia.com/api/v1/search?query={query}&tags=story&hitsPerPage=3"
)

_TIMEOUT = aiohttp.ClientTimeout(total=config.fetch_timeout_seconds)
_USER_AGENT = "ResearchAgent/0.1 (https://github.com/Pulkit12dhingra/research-agent)"
_SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


# ── Individual source fetchers (each is an async coroutine) ──────────────────


async def _fetch_wikipedia_summary(
    session: aiohttp.ClientSession, query: str
) -> list[Article]:
    """Fetch the Wikipedia summary card for the topic."""
    url = WIKIPEDIA_SUMMARY.format(query=query.replace(" ", "_"))
    try:
        async with session.get(url, timeout=_TIMEOUT) as resp:
            if resp.status != 200:
                return []
            data = await resp.json()
            return [
                Article(
                    source="Wikipedia",
                    title=data.get("title", ""),
                    content=data.get("extract", "")[:600],
                    url=data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                    relevance=0.92,
                )
            ]
    except Exception as exc:
        print(f"  [FETCH] wikipedia_summary error: {exc}")
        return []


async def _fetch_wikipedia_search(
    session: aiohttp.ClientSession, query: str
) -> list[Article]:
    """Search Wikipedia for related articles."""
    url = WIKIPEDIA_SEARCH.format(query=query.replace(" ", "+"))
    try:
        async with session.get(url, timeout=_TIMEOUT) as resp:
            if resp.status != 200:
                return []
            data = await resp.json()
            results = data.get("query", {}).get("search", [])
            articles = []
            for r in results[: config.max_articles_per_source]:
                # strip HTML highlight tags from snippet
                snippet = (
                    r.get("snippet", "")
                    .replace('<span class="searchmatch">', "")
                    .replace("</span>", "")
                )
                articles.append(
                    Article(
                        source="Wikipedia Search",
                        title=r["title"],
                        content=snippet[:400],
                        url=f"https://en.wikipedia.org/wiki/{r['title'].replace(' ', '_')}",
                        relevance=0.78,
                    )
                )
            return articles
    except Exception as exc:
        print(f"  [FETCH] wikipedia_search error: {exc}")
        return []


async def _fetch_hackernews(
    session: aiohttp.ClientSession, query: str
) -> list[Article]:
    """Search HackerNews for community discussions on the topic."""
    url = HACKERNEWS_SEARCH.format(query=query.replace(" ", "+"))
    try:
        async with session.get(url, timeout=_TIMEOUT) as resp:
            if resp.status != 200:
                return []
            data = await resp.json()
            hits = data.get("hits", [])
            articles = []
            for h in hits[: config.max_articles_per_source]:
                if not h.get("title"):
                    continue
                body = (
                    h.get("story_text") or h.get("comment_text") or h.get("title", "")
                )
                articles.append(
                    Article(
                        source="HackerNews",
                        title=h["title"],
                        content=body[:400],
                        url=h.get(
                            "url",
                            f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                        ),
                        relevance=0.70,
                    )
                )
            return articles
    except Exception as exc:
        print(f"  [FETCH] hackernews error: {exc}")
        return []


# ── Public entry-point ────────────────────────────────────────────────────────


async def run_fetch_agents(query: str) -> list[Article]:
    """
    Launch all three fetch coroutines SIMULTANEOUSLY via asyncio.gather().

    The key insight: each `await session.get(...)` suspends *only that
    coroutine*, letting the others make progress. If Wikipedia takes 1.2 s
    and HN takes 0.6 s, total elapsed ≈ 1.2 s — not 1.8 s.

    `return_exceptions=True` means one source failing doesn't abort the others.
    """
    print(f"\n  [ASYNCIO] Firing 3 fetch agents in parallel for: '{query}'")

    connector = aiohttp.TCPConnector(ssl=_SSL_CONTEXT)
    async with aiohttp.ClientSession(
        connector=connector,
        headers={"User-Agent": _USER_AGENT},
    ) as session:
        results = await asyncio.gather(
            _fetch_wikipedia_summary(session, query),
            _fetch_wikipedia_search(session, query),
            _fetch_hackernews(session, query),
            return_exceptions=True,  # one source failure ≠ total failure
        )

    articles: list[Article] = []
    source_counts: dict[str, int] = {}
    for batch in results:
        if isinstance(batch, list):
            articles.extend(batch)
            for a in batch:
                source_counts[a.source] = source_counts.get(a.source, 0) + 1

    print(f"  [ASYNCIO] Fetched {len(articles)} articles — {source_counts}")
    return articles
