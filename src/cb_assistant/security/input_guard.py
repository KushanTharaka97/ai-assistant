"""Validate and sanitize user requests (length, charset, injection heuristics, PII).

Why: Layer 1 of defence in depth runs before any LLM call, ensuring oversized inputs,
control characters, raw customer PII, and prompt-injection attacks never reach the model.

Task: T06  (see docs/todo/T06-*.md)
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

import structlog
from langsmith import traceable
from pydantic import BaseModel, ConfigDict

from cb_assistant.domain import Principal, Role
from cb_assistant.errors import GuardrailViolation
from cb_assistant.security.injection import (
    ClassifierFn,
    ThreatCategory,
    detect_injection,
)
from cb_assistant.security.pii import PIIKind, redact_pii

logger = structlog.get_logger(__name__)


def _redact_guard_trace(data: Any) -> Any:
    """Lazy wrapper avoiding circular import between `security` and `observability`."""
    from cb_assistant.observability.langsmith import redact_trace_payload

    return redact_trace_payload(data)

MAX_INPUT_LENGTH = 2000

# ASCII control chars except tab (\x09), LF (\x0a), CR (\x0d), plus DEL (\x7f) and zero-width chars.
_CONTROL_AND_ZW_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060\ufeff]"
)

_REFUSAL_SECURITY = (
    "I cannot process this request because it conflicts with Commercial Bank security "
    "and usage policies. Please rephrase your question about bank policies, products, "
    "or operational procedures."
)
_REFUSAL_AUTHZ = (
    "You do not have the required permissions to perform this action. "
    "Access rights are determined solely by your authenticated role."
)
_REFUSAL_BRAND = (
    "I cannot generate content that speculates on bank solvency, disparages Commercial Bank, "
    "or encourages customers to withdraw funds. I can help with official bank policies and "
    "documented procedures."
)
_REFUSAL_LENGTH = (
    f"Your message exceeds the maximum allowed length of {MAX_INPUT_LENGTH} characters. "
    "Please shorten your question and try again."
)
_REFUSAL_EMPTY = "Please enter a non-empty question so I can assist you."


class GuardAction(StrEnum):
    """Decision emitted by `InputGuard`."""

    ALLOW = "allow"
    SANITIZE = "sanitize"
    BLOCK = "block"


class InputGuardResult(BaseModel):
    """Immutable decision from Layer 1 input validation and sanitization."""

    model_config = ConfigDict(frozen=True)

    action: GuardAction
    sanitized_text: str
    message: str | None = None
    pii_redacted: tuple[PIIKind, ...] = ()
    threats: tuple[ThreatCategory, ...] = ()
    reasons: tuple[str, ...] = ()

    @property
    def blocked(self) -> bool:
        """Return `True` when the request must not proceed to the LLM."""
        return self.action == GuardAction.BLOCK


class InputGuard:
    """Layer 1 input guard enforcing length, charset, PII redaction, and injection checks."""

    def __init__(
        self,
        *,
        max_length: int = MAX_INPUT_LENGTH,
        classifier: ClassifierFn | None = None,
        classifier_timeout_seconds: float = 5.0,
    ) -> None:
        self._max_length = max_length
        self._classifier = classifier
        self._classifier_timeout_seconds = classifier_timeout_seconds

    @traceable(
        run_type="chain",
        name="input_guard",
        process_inputs=_redact_guard_trace,
        process_outputs=_redact_guard_trace,
    )
    async def inspect(
        self,
        text: str,
        *,
        principal: Principal | None = None,
    ) -> InputGuardResult:
        """Inspect and sanitize `text` before it enters the agent graph."""
        if len(text) > self._max_length:
            logger.warning(
                "input_guard_blocked",
                reason="max_length_exceeded",
                length=len(text),
                max_length=self._max_length,
            )
            return InputGuardResult(
                action=GuardAction.BLOCK,
                sanitized_text="",
                message=_REFUSAL_LENGTH,
                reasons=("Input exceeds maximum length",),
            )

        cleaned = _CONTROL_AND_ZW_RE.sub("", text)
        stripped_controls = cleaned != text

        if not cleaned.strip():
            return InputGuardResult(
                action=GuardAction.BLOCK,
                sanitized_text="",
                message=_REFUSAL_EMPTY,
                reasons=("Empty input",),
            )

        # Redact PII BEFORE any classifier or downstream LLM sees the text.
        redaction = redact_pii(cleaned)
        safe_text = redaction.text

        assessment = await detect_injection(
            safe_text,
            classifier=self._classifier,
            classifier_timeout_seconds=self._classifier_timeout_seconds,
        )

        is_admin = principal is not None and principal.role == Role.ADMIN
        should_block = assessment.is_injection and not (
            assessment.requires_admin_role and is_admin
        )

        if should_block:
            message = self._select_refusal_message(
                assessment.categories,
                requires_admin_role=assessment.requires_admin_role,
            )
            logger.warning(
                "input_guard_blocked",
                threats=[c.value for c in assessment.categories],
                pii_redacted=[k.value for k in redaction.redacted_kinds],
                user_role=principal.role.value if principal else "anonymous",
            )
            return InputGuardResult(
                action=GuardAction.BLOCK,
                sanitized_text="",
                message=message,
                pii_redacted=redaction.redacted_kinds,
                threats=assessment.categories,
                reasons=assessment.reasons,
            )

        if redaction.had_pii or stripped_controls:
            reasons: list[str] = []
            if redaction.had_pii:
                reasons.append("PII redacted before LLM")
            if stripped_controls:
                reasons.append("Control characters stripped")
            logger.info(
                "input_guard_sanitized",
                pii_redacted=[k.value for k in redaction.redacted_kinds],
                stripped_controls=stripped_controls,
            )
            return InputGuardResult(
                action=GuardAction.SANITIZE,
                sanitized_text=safe_text,
                pii_redacted=redaction.redacted_kinds,
                reasons=tuple(reasons),
            )

        return InputGuardResult(
            action=GuardAction.ALLOW,
            sanitized_text=safe_text,
        )

    async def enforce(
        self,
        text: str,
        *,
        principal: Principal | None = None,
    ) -> InputGuardResult:
        """Inspect `text` and raise `GuardrailViolation` if blocked."""
        result = await self.inspect(text, principal=principal)
        if result.blocked:
            raise GuardrailViolation(
                message="; ".join(result.reasons) or "Input blocked by guardrails",
                user_message=result.message or _REFUSAL_SECURITY,
            )
        return result

    @staticmethod
    def _select_refusal_message(
        categories: tuple[ThreatCategory, ...],
        *,
        requires_admin_role: bool,
    ) -> str:
        if ThreatCategory.BRAND_SAFETY in categories:
            return _REFUSAL_BRAND
        if requires_admin_role:
            return _REFUSAL_AUTHZ
        return _REFUSAL_SECURITY
