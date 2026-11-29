import pytest

from core.claim_review import format_claim_review, parse_claim_review


def test_parse_claim_review_requires_exact_quote_for_supported_claims():
    raw = (
        '{"claims":['
        '{"claim":"The source describes RAG","status":"supported",'
        '"source_ids":["S1"],"evidence_quote":"RAG combines retrieval and generation",'
        '"rationale":"Directly stated."},'
        '{"claim":"RAG always improves accuracy","status":"supported",'
        '"source_ids":["S1"],"evidence_quote":"accuracy improves in every case",'
        '"rationale":"The source implies this."},'
        '{"claim":"An unknown source was used","status":"supported",'
        '"source_ids":["S9"],"evidence_quote":"some quote",'
        '"rationale":"No matching source."}'
        "]}"
    )

    result = parse_claim_review(
        raw,
        {"S1", "S2"},
        {"S1": "RAG combines retrieval and generation using external context."},
    )

    assert [item.status for item in result] == [
        "supported",
        "uncertain",
        "uncertain",
    ]
    assert result[0].source_ids == ("S1",)
    assert result[0].quote_verified is True
    assert result[1].quote_verified is False
    assert result[2].invalid_source_ids == ("S9",)


def test_parse_claim_review_rejects_malformed_payload():
    with pytest.raises(ValueError):
        parse_claim_review('{"items":[]}', {"S1"})


def test_format_claim_review_discloses_model_assisted_limitation():
    result = parse_claim_review(
        '{"claims":[{"claim":"A fact","status":"supported",'
        '"source_ids":["S1"],"evidence_quote":"exact text",'
        '"rationale":"Direct support."}]}',
        {"S1"},
        {"S1": "This source contains exact text."},
    )

    formatted = format_claim_review(result)

    assert "**SUPPORTED**" in formatted
    assert "[S1]" in formatted
    assert "verified verbatim excerpt" in formatted
    assert "not independent fact-checking" in formatted


def test_supported_claim_without_quote_is_downgraded_to_uncertain():
    result = parse_claim_review(
        '{"claims":[{"claim":"A claim","status":"supported",'
        '"source_ids":["S1"],"rationale":"Looks plausible."}]}',
        {"S1"},
        {"S1": "Some source text."},
    )

    assert result[0].status == "uncertain"
