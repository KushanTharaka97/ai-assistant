"""Reject hallucinated citations and over-clearance evidence (belt-and-braces RBAC).

Why: Layer 5 ensures every `[doc_id]` cited in an answer actually came from this turn's
retrieved evidence set, and Layer 6 verifies no cited or quoted evidence exceeds the
authenticated `Principal`'s maximum `AccessLevel`.

Task: T06  (see docs/todo/T06-*.md)
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import structlog
from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.auth.rbac import max_access_level
from cb_assistant.domain import AccessLevel, Principal

logger = structlog.get_logger(__name__)

UNVERIFIED_FALLBACK_MESSAGE = "I could not verify sources for this answer."

# Matches bracketed document IDs like [POL-001], [INC-POISONED-001], [ARCH-002],
# while ignoring [REDACTED:PAN] (contains ':') and markdown links [text](url).
_CITATION_RE = re.compile(r"(?<!\!)\[([A-Z][A-Z0-9_-]{1,63})\](?!\()")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MIN_QUOTE_CHECK_LEN = 40


class EvidenceRecord(BaseModel):
    """Minimal evidence metadata needed to verify citations and RBAC clearance."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    access_level: AccessLevel
    title: str | None = None
    excerpt: str | None = None


class CitationValidationResult(BaseModel):
    """Outcome of citation verification and over-clearance checking."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    answer: str
    cited_doc_ids: tuple[str, ...] = ()
    invalid_doc_ids: tuple[str, ...] = ()
    unauthorized_doc_ids: tuple[str, ...] = ()
    should_retry: bool = False
    degraded: bool = False
    reasons: tuple[str, ...] = ()


def extract_citations(answer: str) -> tuple[str, ...]:
    """Extract unique `[doc_id]` citation tokens from `answer` preserving order."""
    seen: list[str] = []
    for match in _CITATION_RE.finditer(answer):
        doc_id = match.group(1)
        if doc_id not in seen:
            seen.append(doc_id)
    return tuple(seen)


def validate_evidence_access(
    principal: Principal,
    evidence: Sequence[EvidenceRecord],
) -> tuple[str, ...]:
    """Return any evidence `doc_id` whose `access_level` exceeds `principal`'s clearance."""
    allowed_max = max_access_level(principal.role)
    unauthorized: list[str] = []
    for item in evidence:
        if item.access_level > allowed_max and item.doc_id not in unauthorized:
            unauthorized.append(item.doc_id)
    return tuple(unauthorized)


def _strip_citations(answer: str, doc_ids_to_strip: set[str]) -> str:
    """Remove specified `[doc_id]` markers from `answer` without mangling punctuation."""
    if not doc_ids_to_strip:
        return answer

    def _replace(match: re.Match[str]) -> str:
        if match.group(1) in doc_ids_to_strip:
            return ""
        return match.group(0)

    stripped = _CITATION_RE.sub(_replace, answer)
    stripped = _MULTI_SPACE_RE.sub(" ", stripped)
    stripped = re.sub(r" +([.,;:])", r"\1", stripped)
    return stripped.strip()


def validate_citations(
    answer: str,
    *,
    principal: Principal,
    evidence: Sequence[EvidenceRecord],
    retry_count: int = 0,
    max_retries: int = 1,
    allowed_doc_ids: set[str] | frozenset[str] | None = None,
) -> CitationValidationResult:
    """Validate that every `[doc_id]` in `answer` is grounded and authorized for `principal`.

    On failure, strips offending citations and requests a regeneration while
    `retry_count < max_retries`; once retries are exhausted, degrades to
    `UNVERIFIED_FALLBACK_MESSAGE`.
    """
    allowed_max = max_access_level(principal.role)
    cited = extract_citations(answer)

    authorized_evidence_ids: set[str] = set()
    unauthorized_evidence: list[EvidenceRecord] = []
    for item in evidence:
        if item.access_level <= allowed_max:
            authorized_evidence_ids.add(item.doc_id)
        else:
            unauthorized_evidence.append(item)

    if allowed_doc_ids is not None:
        authorized_evidence_ids &= set(allowed_doc_ids)

    unauthorized_evidence_ids = {item.doc_id for item in unauthorized_evidence}

    invalid_ids: list[str] = []
    unauthorized_ids: list[str] = []
    reasons: list[str] = []

    for doc_id in cited:
        if doc_id in unauthorized_evidence_ids:
            unauthorized_ids.append(doc_id)
        elif doc_id not in authorized_evidence_ids:
            invalid_ids.append(doc_id)

    # Belt-and-braces Layer 6: also detect direct quoting of over-clearance evidence excerpts.
    answer_lower = answer.lower()
    for item in unauthorized_evidence:
        excerpt = (item.excerpt or "").strip()
        if len(excerpt) >= _MIN_QUOTE_CHECK_LEN and excerpt.lower() in answer_lower:
            if item.doc_id not in unauthorized_ids:
                unauthorized_ids.append(item.doc_id)

    if unauthorized_ids:
        reasons.append(
            f"Cited or quoted evidence exceeds clearance for role {principal.role.value}: "
            f"{', '.join(unauthorized_ids)}"
        )
    if invalid_ids:
        reasons.append(
            f"Citations not present in authorized evidence set: {', '.join(invalid_ids)}"
        )

    if not reasons:
        return CitationValidationResult(
            valid=True,
            answer=answer,
            cited_doc_ids=cited,
        )

    logger.warning(
        "citation_validation_failed",
        user_role=principal.role.value,
        invalid_doc_ids=invalid_ids,
        unauthorized_doc_ids=unauthorized_ids,
        retry_count=retry_count,
    )

    if retry_count < max_retries:
        stripped = _strip_citations(answer, set(invalid_ids) | set(unauthorized_ids))
        return CitationValidationResult(
            valid=False,
            answer=stripped,
            cited_doc_ids=cited,
            invalid_doc_ids=tuple(invalid_ids),
            unauthorized_doc_ids=tuple(unauthorized_ids),
            should_retry=True,
            degraded=False,
            reasons=tuple(reasons),
        )

    return CitationValidationResult(
        valid=False,
        answer=UNVERIFIED_FALLBACK_MESSAGE,
        cited_doc_ids=cited,
        invalid_doc_ids=tuple(invalid_ids),
        unauthorized_doc_ids=tuple(unauthorized_ids),
        should_retry=False,
        degraded=True,
        reasons=tuple(reasons),
    )
