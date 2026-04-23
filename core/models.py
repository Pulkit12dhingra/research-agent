"""
Shared data models used across all agents and the orchestrator.
Pure dataclasses — no business logic here.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Article:
    """A piece of content retrieved by a fetch agent."""
    source: str
    title: str
    content: str
    url: str
    relevance: float = 0.8

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "title": self.title,
            "content": self.content,
            "url": self.url,
            "relevance": self.relevance,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Article":
        return cls(**d)


@dataclass
class Message:
    """A single turn in the conversation."""
    role: str                                        # "user" | "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class AnalysisReport:
    """Output from the subprocess analysis agent."""
    article_count: int
    by_source: dict[str, int]
    avg_relevance: float
    top_articles: list[dict]
    top_keywords: list[tuple[str, int]]

    def summary_text(self) -> str:
        lines = [f"Analyzed {self.article_count} articles from {len(self.by_source)} sources."]
        lines.append(f"Average relevance: {self.avg_relevance:.2f}")
        for a in self.top_articles[:2]:
            lines.append(f"  • [{a['source']}] {a['title']} (score: {a['relevance']:.2f})")
        kw = ", ".join(w for w, _ in self.top_keywords[:5])
        lines.append(f"Top keywords: {kw}")
        return "\n".join(lines)


@dataclass
class ConversationState:
    """
    The full in-memory state for one chat session.

    Short-term  → `messages` list (RAM, instant access)
    Long-term   → synced to SQLite via memory_agent (threading)
    """
    session_id: str
    messages: list[Message] = field(default_factory=list)
    summary: str = ""                           # compressed older history
    articles: list[Article] = field(default_factory=list)
    embeddings: list[list[float]] = field(default_factory=list)
    last_analysis: Optional[AnalysisReport] = None
