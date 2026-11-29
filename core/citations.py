"""Citation formatting and deterministic reference-coverage auditing."""

from dataclasses import dataclass
import re
from collections.abc import Iterable

from core.models import Article

_CITATION_RE = re.compile(r"\[((?:S\d+)(?:\s*,\s*S\d+)*)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+")


@dataclass(frozen=True)
class CitationAudit:
    """Deterministic checks over citation IDs and sentence-level coverage."""

    valid_citations: tuple[str, ...]
    invalid_citations: tuple[str, ...]
    uncited_sentences: tuple[str, ...]


def format_cited_context(articles: Iterable[Article]) -> tuple[str, dict[str, Article]]:
    """Format evidence with stable IDs and return the ID-to-article mapping."""
    source_map: dict[str, Article] = {}
    blocks: list[str] = []
    for index, article in enumerate(articles, start=1):
        source_id = f"S{index}"
        source_map[source_id] = article
        blocks.append(
            f"[{source_id}] {article.source} — {article.title}\n"
            f"    {article.content[:600].strip()}\n"
            f"    URL: {article.url}"
        )
    if not blocks:
        return "No relevant sources were retrieved.", source_map
    return "\n\n".join(blocks), source_map


def audit_citations(answer: str, valid_source_ids: Iterable[str]) -> CitationAudit:
    """Check that cited IDs exist and substantive answer sentences cite evidence.

    This is a reference-integrity and coverage check, not semantic entailment.
    """
    allowed = set(valid_source_ids)
    valid_found: set[str] = set()
    invalid_found: set[str] = set()
    uncited: list[str] = []

    for raw_sentence in _SENTENCE_SPLIT_RE.split(answer):
        sentence = re.sub(
            r"^\s*(?:[-*+]\s+|\d+[.)]\s+|#{1,6}\s*)", "", raw_sentence
        ).strip()
        if not sentence or sentence.startswith("```"):
            continue
        if len(re.findall(r"\b\w+\b", sentence)) < 5:
            continue

        citation_groups = _CITATION_RE.findall(sentence)
        if not citation_groups:
            uncited.append(sentence)
            continue

        references = [
            reference
            for group in citation_groups
            for reference in re.findall(r"S\d+", group.upper())
        ]
        for reference in references:
            if reference in allowed:
                valid_found.add(reference)
            else:
                invalid_found.add(reference)

    return CitationAudit(
        valid_citations=tuple(sorted(valid_found, key=lambda value: int(value[1:]))),
        invalid_citations=tuple(
            sorted(invalid_found, key=lambda value: int(value[1:]))
        ),
        uncited_sentences=tuple(uncited),
    )


def format_source_bibliography(source_map: dict[str, Article]) -> str:
    """Render the exact retrieved sources used as citation targets."""
    lines = ["## Sources"]
    if not source_map:
        lines.append("- No sources were available.")
        return "\n".join(lines)
    for source_id, article in source_map.items():
        lines.append(
            f"- [{source_id}] {article.title} ({article.source}) — {article.url}"
        )
    return "\n".join(lines)


def format_audit_summary(audit: CitationAudit) -> str:
    """Explain what the deterministic audit checked and what it could not."""
    parts = [
        f"Evidence reference check: {len(audit.valid_citations)} valid source ID(s)",
        f"{len(audit.uncited_sentences)} substantive sentence(s) without citations",
    ]
    if audit.invalid_citations:
        parts.append(
            "invalid source ID(s): "
            + ", ".join(f"[{item}]" for item in audit.invalid_citations)
        )
    else:
        parts.append("no unknown source IDs")
    summary = "; ".join(parts) + "."
    if audit.uncited_sentences or audit.invalid_citations:
        summary += (
            " Review the uncited or invalid references before relying on those claims."
        )
    if audit.uncited_sentences:
        flagged = " | ".join(
            f'"{sentence[:240]}"' for sentence in audit.uncited_sentences[:5]
        )
        summary += f" Uncited statements: {flagged}"
    summary += (
        " This automated check validates reference existence and citation coverage; "
        "it does not establish that a cited source semantically supports each claim."
    )
    return summary
