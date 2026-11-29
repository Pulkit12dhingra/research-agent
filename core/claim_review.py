"""LLM-assisted claim-to-source support review.

The parser validates source IDs and exact evidence-quote presence. It does not
independently establish that a quote semantically entails a claim.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
import re


@dataclass(frozen=True)
class ClaimAssessment:
    """One factual claim and the verifier's assessment of its evidence."""

    claim: str
    status: str
    source_ids: tuple[str, ...]
    rationale: str
    evidence_quote: str = ""
    quote_verified: bool = False
    invalid_source_ids: tuple[str, ...] = ()


def parse_claim_review(
    raw: str,
    valid_source_ids: Iterable[str],
    source_texts: Mapping[str, str] | None = None,
) -> tuple[ClaimAssessment, ...]:
    """Parse a JSON review and constrain statuses, references, and exact quotes."""
    text = raw.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        text = re.sub(
            r"^" + fence + r"(?:json)?\s*|\s*" + fence + r"$",
            "",
            text,
            flags=re.I,
        )

    payload = json.loads(text)
    if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list):
        raise ValueError("Claim review must be a JSON object with a claims array.")

    allowed = set(valid_source_ids)
    source_texts = source_texts or {}
    assessments = []
    for item in payload["claims"][:30]:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim", "")).strip()
        if not claim:
            continue
        status = str(item.get("status", "uncertain")).lower().strip()
        if status not in {"supported", "unsupported", "uncertain"}:
            status = "uncertain"
        raw_ids = item.get("source_ids", [])
        if not isinstance(raw_ids, list):
            raw_ids = []
        requested_ids = tuple(
            dict.fromkeys(
                str(source_id).strip().upper()
                for source_id in raw_ids
                if re.fullmatch(r"S\d+", str(source_id).strip(), flags=re.I)
            )
        )
        valid_ids = tuple(
            source_id for source_id in requested_ids if source_id in allowed
        )
        invalid_ids = tuple(
            source_id for source_id in requested_ids if source_id not in allowed
        )
        quote = str(item.get("evidence_quote", "")).strip()
        quote_verified = bool(
            quote
            and any(quote in source_texts.get(source_id, "") for source_id in valid_ids)
        )
        if invalid_ids or (
            status == "supported" and (not valid_ids or not quote_verified)
        ):
            status = "uncertain"
        assessments.append(
            ClaimAssessment(
                claim=claim,
                status=status,
                source_ids=valid_ids,
                rationale=str(item.get("rationale", "")).strip(),
                evidence_quote=quote,
                quote_verified=quote_verified,
                invalid_source_ids=invalid_ids,
            )
        )
    return tuple(assessments)


def format_claim_review(assessments: tuple[ClaimAssessment, ...]) -> str:
    """Format the review with explicit model-assisted limitations."""
    lines = ["## Claim-to-source review (LLM-assisted)"]
    if not assessments:
        lines.append("No assessable factual claims were returned by the review.")
    for index, assessment in enumerate(assessments, start=1):
        refs = ", ".join(f"[{source_id}]" for source_id in assessment.source_ids)
        if assessment.invalid_source_ids:
            invalid = ", ".join(
                f"[{source_id}]" for source_id in assessment.invalid_source_ids
            )
            refs = f"{refs}; invalid reference(s) ignored: {invalid}".strip("; ")
        suffix = f" — {refs}" if refs else ""
        lines.append(
            f"{index}. **{assessment.status.upper()}** — {assessment.claim}{suffix}"
        )
        if assessment.evidence_quote:
            quote_status = (
                "verified verbatim excerpt"
                if assessment.quote_verified
                else "unverified excerpt"
            )
            lines.append(
                f'   - Evidence ({quote_status}): "{assessment.evidence_quote}"'
            )
        if assessment.rationale:
            lines.append(f"   - Review note: {assessment.rationale}")
    lines.append(
        "This is an LLM-assisted assessment, not independent fact-checking. "
        "A verbatim excerpt confirms that text exists in a cited source, not that it "
        "necessarily entails the full claim; review the source before relying on it."
    )
    return "\n".join(lines)
