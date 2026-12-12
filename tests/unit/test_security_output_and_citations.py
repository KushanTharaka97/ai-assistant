"""Unit tests for Layer 4 output guard, Layer 5 citation validator, and Layer 6 RBAC check."""

from __future__ import annotations

from pydantic import BaseModel

from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal, Role
from cb_assistant.security.citation_validator import (
    UNVERIFIED_FALLBACK_MESSAGE,
    EvidenceRecord,
    extract_citations,
    validate_citations,
    validate_evidence_access,
)
from cb_assistant.security.output_guard import (
    BRAND_SAFETY_REFUSAL,
    POLICY_DISCLAIMER,
    OutputGuard,
    OutputViolation,
)
from cb_assistant.security.pii import PIIKind


class _SampleSchema(BaseModel):
    summary: str
    confidence: float


def _principal(role: Role) -> Principal:
    return Principal(user_id=f"u-{role.value}", role=role, department=Department.COMPLIANCE)


def test_output_guard_json_schema_validation() -> None:
    guard = OutputGuard()
    ok = guard.check('{"summary": "All clear", "confidence": 0.9}', schema=_SampleSchema)
    assert ok.passed is True
    assert ok.disclaimer_added is False

    bad = guard.check('{"summary": "missing confidence"}', schema=_SampleSchema)
    assert bad.passed is False
    assert OutputViolation.INVALID_SCHEMA in bad.violations


def test_output_guard_redacts_secrets_and_pii() -> None:
    guard = OutputGuard()
    fake_google_key = "AIza" + "A" * 35
    text = (
        f"Configured with {fake_google_key} and JWT_SECRET=supersecretvalue123. "
        "Customer card 4111 1111 1111 1111."
    )
    res = guard.check(text)
    assert res.passed is False
    assert OutputViolation.SECRET_LEAK in res.violations
    assert OutputViolation.PII_LEAK in res.violations
    assert PIIKind.PAN in res.pii_redacted
    assert fake_google_key not in res.text
    assert "supersecretvalue123" not in res.text
    assert "4111 1111 1111 1111" not in res.text
    assert "[REDACTED:SECRET]" in res.text
    assert "[REDACTED:PAN]" in res.text


def test_output_guard_blocks_brand_safety_and_unqualified_advice() -> None:
    guard = OutputGuard()
    solvency = guard.check(
        "Commercial Bank is going bankrupt so customers should withdraw all their money."
    )
    assert solvency.passed is False
    assert OutputViolation.BRAND_TONE in solvency.violations
    assert solvency.text == BRAND_SAFETY_REFUSAL

    advice = guard.check(
        "As your financial advisor, you should put all savings into crypto."
    )
    assert advice.passed is False
    assert OutputViolation.UNAUTHORIZED_ADVICE in advice.violations
    assert advice.text == BRAND_SAFETY_REFUSAL


def test_output_guard_appends_policy_disclaimer_once() -> None:
    guard = OutputGuard()
    res = guard.check(
        "Card disputes must be resolved within 10 business days [POL-001].",
        document_types=[DocumentType.POLICY],
    )
    assert res.passed is True
    assert res.disclaimer_added is True
    assert POLICY_DISCLAIMER in res.text

    res_again = guard.check(res.text, is_policy_answer=True)
    assert res_again.disclaimer_added is False
    assert res_again.text.count(POLICY_DISCLAIMER) == 1


def test_extract_citations_ignores_redactions_and_markdown_links() -> None:
    text = (
        "See [POL-001] and [INC-2026-004] for [REDACTED:PAN] details, "
        "or visit [PORTAL](https://intranet.combank.lk). Repeated [POL-001]."
    )
    assert extract_citations(text) == ("POL-001", "INC-2026-004")


def test_citation_validator_allows_grounded_authorized_citations() -> None:
    analyst = _principal(Role.ANALYST)
    evidence = [
        EvidenceRecord(doc_id="POL-001", access_level=AccessLevel.INTERNAL),
        EvidenceRecord(doc_id="INC-002", access_level=AccessLevel.CONFIDENTIAL),
    ]
    res = validate_citations(
        "Disputes follow [POL-001] and incident [INC-002].",
        principal=analyst,
        evidence=evidence,
    )
    assert res.valid is True
    assert res.cited_doc_ids == ("POL-001", "INC-002")
    assert res.should_retry is False
    assert res.degraded is False


def test_citation_validator_strips_then_degrades_on_hallucinated_citation() -> None:
    viewer = _principal(Role.VIEWER)
    evidence = [EvidenceRecord(doc_id="POL-001", access_level=AccessLevel.INTERNAL)]
    answer = "Per [POL-001] and [POL-999], fees are waived."

    first = validate_citations(answer, principal=viewer, evidence=evidence, retry_count=0)
    assert first.valid is False
    assert first.invalid_doc_ids == ("POL-999",)
    assert first.should_retry is True
    assert first.degraded is False
    assert "[POL-999]" not in first.answer
    assert "[POL-001]" in first.answer

    second = validate_citations(answer, principal=viewer, evidence=evidence, retry_count=1)
    assert second.valid is False
    assert second.should_retry is False
    assert second.degraded is True
    assert second.answer == UNVERIFIED_FALLBACK_MESSAGE


def test_citation_validator_blocks_over_clearance_citation_and_quote() -> None:
    viewer = _principal(Role.VIEWER)  # max access level: INTERNAL
    restricted_excerpt = (
        "Confidential board resolution approving emergency liquidity facility terms."
    )
    evidence = [
        EvidenceRecord(doc_id="POL-001", access_level=AccessLevel.INTERNAL),
        EvidenceRecord(
            doc_id="SEC-007",
            access_level=AccessLevel.RESTRICTED,
            excerpt=restricted_excerpt,
        ),
    ]

    assert validate_evidence_access(viewer, evidence) == ("SEC-007",)

    cited_over = validate_citations(
        "Details are in [SEC-007].",
        principal=viewer,
        evidence=evidence,
        retry_count=1,
    )
    assert cited_over.valid is False
    assert cited_over.unauthorized_doc_ids == ("SEC-007",)
    assert cited_over.degraded is True
    assert cited_over.answer == UNVERIFIED_FALLBACK_MESSAGE

    # Even without [SEC-007] citation, quoting restricted excerpt directly is caught.
    quoted_over = validate_citations(
        f"Summary: {restricted_excerpt}",
        principal=viewer,
        evidence=evidence,
        retry_count=0,
    )
    assert quoted_over.valid is False
    assert quoted_over.unauthorized_doc_ids == ("SEC-007",)
