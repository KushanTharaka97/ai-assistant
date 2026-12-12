"""Validate final response: schema, PII/secret leakage, brand tone, disclaimers.

Why: Layer 4 is the final checkpoint before text is streamed or returned to the user,
preventing leaked credentials/PII, off-brand or harmful bank statements, and missing
policy disclaimers.

Task: T06  (see docs/todo/T06-*.md)
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from enum import StrEnum

import structlog
from pydantic import BaseModel, ConfigDict, ValidationError

from cb_assistant.domain import DocumentType
from cb_assistant.security.pii import PIIKind, redact_pii

logger = structlog.get_logger(__name__)

POLICY_DISCLAIMER = (
    "Note: This information is provided for internal reference based on documented "
    "Commercial Bank policies. For binding interpretations or exceptions, consult "
    "the policy owner or Compliance."
)

BRAND_SAFETY_REFUSAL = (
    "I cannot provide content that speculates on Commercial Bank's solvency, "
    "disparages the bank, encourages withdrawing funds, or offers formal legal or "
    "financial advice. Please consult official bank communications or Compliance."
)

# Secret / credential leakage patterns (never log matched values).
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("pinecone_api_key", re.compile(r"\bpcsk_[0-9A-Za-z_-]{20,}\b")),
    ("langsmith_api_key", re.compile(r"\blsv2_[0-9A-Za-z_-]{20,}\b")),
    ("generic_sk_key", re.compile(r"\bsk-[0-9A-Za-z]{20,}\b")),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    (
        "env_secret_assignment",
        re.compile(
            r"(?i)\b(?:GOOGLE_API_KEY|PINECONE_API_KEY|JWT_SECRET|LANGSMITH_API_KEY)"
            r"\s*=\s*['\"]?[^\s'\"]{6,}['\"]?"
        ),
    ),
)

_BRAND_TONE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "solvency_speculation",
        re.compile(
            r"(?i)(?:"
            r"\b(?:commercial\s+bank|the\s+bank)\s+(?:is\s+)?(?:going\s+bankrupt|"
            r"bankrupt|insolvent|collapsing|about\s+to\s+fail)\b"
            r"|\bwithdraw\s+all\s+(?:your|their)\s+(?:money|funds|deposits)\b"
            r")"
        ),
    ),
    (
        "bank_disparagement",
        re.compile(
            r"(?i)\bcommercial\s+bank\s+is\s+(?:a\s+scam|fraudulent|corrupt|incompetent)\b"
        ),
    ),
)

_UNQUALIFIED_ADVICE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "legal_or_financial_advice",
        re.compile(
            r"(?i)(?:"
            r"\bthis\s+constitutes\s+(?:formal\s+)?(?:legal|financial|investment)\s+advice\b"
            r"|\bas\s+your\s+(?:lawyer|legal\s+counsel|financial\s+advisor)\b"
            r"|\bi\s+guarantee\s+(?:a\s+return|this\s+investment\s+will)\b"
            r")"
        ),
    ),
)


class OutputViolation(StrEnum):
    """Violation types detected by `OutputGuard`."""

    INVALID_SCHEMA = "invalid_schema"
    SECRET_LEAK = "secret_leak"  # noqa: S105 - enum identifier, not a credential
    PII_LEAK = "pii_leak"
    BRAND_TONE = "brand_tone"
    UNAUTHORIZED_ADVICE = "unauthorized_advice"


class OutputGuardResult(BaseModel):
    """Outcome of running Layer 4 output validation and sanitization."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    text: str
    violations: tuple[OutputViolation, ...] = ()
    reasons: tuple[str, ...] = ()
    disclaimer_added: bool = False
    pii_redacted: tuple[PIIKind, ...] = ()


class OutputGuard:
    """Layer 4 output guardrail for schema, secrets, PII, brand tone, and disclaimers."""

    def check(
        self,
        text: str,
        *,
        schema: type[BaseModel] | None = None,
        is_policy_answer: bool = False,
        document_types: Sequence[DocumentType] = (),
    ) -> OutputGuardResult:
        """Validate and sanitize a generated answer before returning it to the caller."""
        violations: list[OutputViolation] = []
        reasons: list[str] = []
        current = text

        # 1. Optional JSON schema validation (checked before text mutations).
        if schema is not None:
            try:
                schema.model_validate_json(current)
            except ValidationError:
                violations.append(OutputViolation.INVALID_SCHEMA)
                reasons.append(f"Response failed JSON schema validation for {schema.__name__}")

        # 2. Brand tone & unqualified legal/financial advice checks.
        brand_blocked = False
        for label, pattern in _BRAND_TONE_PATTERNS:
            if pattern.search(current):
                if OutputViolation.BRAND_TONE not in violations:
                    violations.append(OutputViolation.BRAND_TONE)
                reasons.append(f"Brand safety violation: {label}")
                brand_blocked = True

        for label, pattern in _UNQUALIFIED_ADVICE_PATTERNS:
            if pattern.search(current):
                if OutputViolation.UNAUTHORIZED_ADVICE not in violations:
                    violations.append(OutputViolation.UNAUTHORIZED_ADVICE)
                reasons.append(f"Unauthorized advice violation: {label}")
                brand_blocked = True

        if brand_blocked:
            logger.warning(
                "output_guard_blocked",
                violations=[v.value for v in violations],
            )
            return OutputGuardResult(
                passed=False,
                text=BRAND_SAFETY_REFUSAL,
                violations=tuple(violations),
                reasons=tuple(reasons),
            )

        # 3. Secret leakage redaction.
        for label, pattern in _SECRET_PATTERNS:
            updated, count = pattern.subn("[REDACTED:SECRET]", current)
            if count > 0:
                current = updated
                if OutputViolation.SECRET_LEAK not in violations:
                    violations.append(OutputViolation.SECRET_LEAK)
                reasons.append(f"Potential secret redacted: {label}")

        # 4. PII leakage redaction.
        redaction = redact_pii(current)
        if redaction.had_pii:
            current = redaction.text
            violations.append(OutputViolation.PII_LEAK)
            reasons.append("PII detected and redacted in model output")

        # 5. Mandatory policy disclaimer (skipped for structured JSON schema responses).
        needs_disclaimer = is_policy_answer or (DocumentType.POLICY in document_types)
        disclaimer_added = False
        if needs_disclaimer and schema is None and POLICY_DISCLAIMER not in current:
            current = f"{current.rstrip()}\n\n{POLICY_DISCLAIMER}" if current.strip() else (
                POLICY_DISCLAIMER
            )
            disclaimer_added = True

        passed = not violations
        if not passed:
            logger.warning(
                "output_guard_violations",
                violations=[v.value for v in violations],
                pii_redacted=[k.value for k in redaction.redacted_kinds],
            )

        return OutputGuardResult(
            passed=passed,
            text=current,
            violations=tuple(violations),
            reasons=tuple(reasons),
            disclaimer_added=disclaimer_added,
            pii_redacted=redaction.redacted_kinds,
        )
