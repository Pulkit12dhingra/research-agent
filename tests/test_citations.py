from core.citations import (
    audit_citations,
    format_audit_summary,
    format_cited_context,
    format_source_bibliography,
)
from core.models import Article


def test_format_cited_context_assigns_stable_source_ids_and_bibliography():
    articles = [
        Article(
            "Wikipedia",
            "Retrieval augmented generation",
            "A short summary.",
            "https://example.com/rag",
        ),
        Article(
            "HackerNews",
            "RAG discussion",
            "A discussion.",
            "https://news.ycombinator.com/item?id=1",
        ),
    ]

    context, source_map = format_cited_context(articles)

    assert "[S1] Wikipedia — Retrieval augmented generation" in context
    assert "[S2] HackerNews — RAG discussion" in context
    assert source_map == {"S1": articles[0], "S2": articles[1]}
    bibliography = format_source_bibliography(source_map)
    assert "[S1] Retrieval augmented generation" in bibliography
    assert "https://example.com/rag" in bibliography


def test_audit_accepts_known_ids_and_flags_unknown_or_uncited_claims():
    answer = (
        "Retrieval augmented generation combines retrieval with generation [S1, S2]. "
        "The system always improves factual accuracy in every domain [S9, S10]. "
        "This final statement has no citation and should be reviewed."
    )

    audit = audit_citations(answer, {"S1", "S2"})

    assert audit.valid_citations == ("S1", "S2")
    assert audit.invalid_citations == ("S9", "S10")
    assert len(audit.uncited_sentences) == 1
    summary = format_audit_summary(audit)
    assert "2 valid source ID(s)" in summary
    assert "1 substantive sentence(s) without citations" in summary
    assert "Uncited statements:" in summary
    assert "This final statement has no citation" in summary
    assert "[S9]" in summary
    assert "does not establish" in summary


def test_audit_handles_empty_source_set_and_empty_answer():
    audit = audit_citations("", set())

    assert audit.valid_citations == ()
    assert audit.invalid_citations == ()
    assert audit.uncited_sentences == ()
