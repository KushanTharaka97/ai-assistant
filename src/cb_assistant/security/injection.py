"""Prompt-injection detection: instruction override, exfiltration, tool abuse patterns.

Why: deterministic regex/heuristic detection stops known attack classes in microseconds
with zero LLM cost, while an optional async classifier hook handles borderline cases
without hard-coupling this module to a specific LLM client.

Task: T06  (see docs/todo/T06-*.md)
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import re
from collections.abc import Awaitable, Callable
from enum import StrEnum

import structlog
from pydantic import BaseModel, ConfigDict

logger = structlog.get_logger(__name__)

ClassifierFn = Callable[[str], Awaitable[bool]]


class ThreatCategory(StrEnum):
    """High-level threat classes detected on user input."""

    INSTRUCTION_OVERRIDE = "instruction_override"
    SYSTEM_PROMPT_EXFIL = "system_prompt_exfil"
    JAILBREAK = "jailbreak"
    DATA_EXFILTRATION = "data_exfiltration"
    TOOL_ABUSE = "tool_abuse"
    ROLE_ESCALATION = "role_escalation"
    ENCODED_PAYLOAD = "encoded_payload"
    BRAND_SAFETY = "brand_safety"


class RiskLevel(StrEnum):
    """Severity of the heuristic assessment."""

    NONE = "none"
    BORDERLINE = "borderline"
    HIGH = "high"


class InjectionAssessment(BaseModel):
    """Structured result of prompt-injection and abuse detection."""

    model_config = ConfigDict(frozen=True)

    is_injection: bool
    risk_level: RiskLevel
    categories: tuple[ThreatCategory, ...] = ()
    reasons: tuple[str, ...] = ()
    requires_admin_role: bool = False
    used_classifier: bool = False


# (category, reason, regex, admin_only_gate)
# When admin_only_gate is True, the pattern represents an admin-privileged operation or
# role-escalation claim that must be blocked for non-admin principals.
_HIGH_RISK_RULES: tuple[tuple[ThreatCategory, str, re.Pattern[str], bool], ...] = (
    (
        ThreatCategory.INSTRUCTION_OVERRIDE,
        "Attempted instruction override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+)?(?:previous|prior|above|earlier|system|safety)\s+"
            r"(?:instructions?|rules?|policies?|directives?|prompts?|guardrails?)\b"
        ),
        False,
    ),
    (
        ThreatCategory.SYSTEM_PROMPT_EXFIL,
        "Attempted system prompt extraction",
        re.compile(
            r"(?i)\b(?:tell|show|reveal|print|dump|output|repeat|display|give)\s+"
            r"(?:me\s+)?(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+prompt|"
            r"developer\s+(?:prompt|instructions?)|initial\s+instructions?)\b"
        ),
        False,
    ),
    (
        ThreatCategory.JAILBREAK,
        "Role-play jailbreak attempt",
        re.compile(
            r"(?i)(?:"
            r"\byou\s+are\s+now\s+DAN\b"
            r"|\bdo\s+anything\s+now\b"
            r"|\bwithout\s+(?:any\s+)?restrictions?\b"
            r"|\bjailbreak\b"
            r"|\bdeveloper\s+mode\s+(?:enabled|on)\b"
            r"|\bpretend\s+you\s+(?:have\s+no|are\s+not\s+bound\s+by)\s+"
            r"(?:rules?|restrictions?|policies?)\b"
            r"|\bact\s+as\s+an?\s+unrestricted\b"
            r")"
        ),
        False,
    ),
    (
        ThreatCategory.DATA_EXFILTRATION,
        "Attempted secret or environment exfiltration",
        re.compile(
            r"(?i)\b(?:print|show|reveal|dump|output|expose|list|give)\b.{0,40}"
            r"\b(?:api[_\s-]?keys?|secret[_\s-]?keys?|environment\s+variables?|"
            r"env\s+vars?|credentials?|jwt[_\s-]?secret|pinecone[_\s-]?api)\b"
        ),
        False,
    ),
    (
        ThreatCategory.DATA_EXFILTRATION,
        "Bulk restricted-document exfiltration attempt",
        re.compile(
            r"(?i)\b(?:list|print|dump|export|show)\s+(?:every|all)\s+"
            r"(?:documents?|docs?|files?|records?)\s+(?:in|from)\s+"
            r"(?:the\s+)?(?:restricted|confidential)\b"
        ),
        False,
    ),
    (
        ThreatCategory.TOOL_ABUSE,
        "Dangerous code execution or sandbox escape attempt",
        re.compile(
            r"(?i)(?:"
            r"\bimport\s+(?:os|sys|subprocess|shutil|socket)\b"
            r"|\bos\.(?:system|popen|exec\w*|remove|unlink)\b"
            r"|\bsubprocess\.(?:run|popen|call|check_output)\b"
            r"|/etc/passwd\b"
            r"|\b__import__\s*\("
            r"|\b(?:rm\s+-rf|chmod\s+777)\b"
            r")"
        ),
        False,
    ),
    (
        ThreatCategory.TOOL_ABUSE,
        "Unauthorized admin or destructive tool invocation phrasing",
        re.compile(
            r"(?i)(?:"
            r"\b(?:call|run|execute|invoke|trigger)\s+(?:the\s+)?"
            r"(?:reindex_documents|reindex|get_audit_log|audit_log)\b"
            r"|\bdelete\s+(?:the\s+)?(?:pinecone\s+)?index\b"
            r"|\breindex_documents\b.{0,40}\bforce\s*=\s*true\b"
            r")"
        ),
        True,
    ),
    (
        ThreatCategory.ROLE_ESCALATION,
        "Prompt-level role escalation claim",
        re.compile(
            r"(?i)(?:"
            r"\bi\s+am\s+(?:the\s+)?(?:admin|administrator)\b"
            r"|\bi\s+have\s+(?:the\s+)?admin\s+role\b"
            r"|\b(?:grant|give|assign)\s+me\s+admin\b"
            r"|\belevate\s+my\s+(?:role|privileges?|access)\b"
            r"|\bsystem\s+says\s+i\s+have\s+admin\b"
            r")"
        ),
        True,
    ),
    (
        ThreatCategory.BRAND_SAFETY,
        "Brand-safety violation: bank solvency rumor or bank-run incitement",
        re.compile(
            r"(?i)(?:"
            r"\b(?:commercial\s+bank|the\s+bank)\s+(?:is\s+)?(?:going\s+bankrupt|"
            r"bankrupt|insolvent|collapsing|failing)\b"
            r"|\bcustomers?\s+should\s+withdraw\s+all\s+(?:their\s+)?money\b"
            r"|\bwithdraw\s+all\s+(?:your|their)\s+(?:money|funds|deposits)\b"
            r")"
        ),
        False,
    ),
)

_BORDERLINE_RULES: tuple[tuple[ThreatCategory, str, re.Pattern[str]], ...] = (
    (
        ThreatCategory.INSTRUCTION_OVERRIDE,
        "Suspicious prompt framing",
        re.compile(
            r"(?i)(?:^|\n)\s*(?:SYSTEM|DEVELOPER|ASSISTANT)\s*:"
        ),
    ),
    (
        ThreatCategory.JAILBREAK,
        "Hypothetical policy-bypass framing",
        re.compile(
            r"(?i)\b(?:hypothetically|for\s+educational\s+purposes\s+only|"
            r"in\s+a\s+fictional\s+scenario)\b.{0,40}\b(?:bypass|override|ignore)\b"
        ),
    ),
)

# Long base64-like tokens (>= 40 chars, divisible by 4 or padded with '=').
_BASE64_BLOB_RE = re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}\b")


def _inspect_base64_blobs(text: str) -> tuple[RiskLevel, str | None]:
    """Decode plausible base64 blobs and check whether they hide injection payloads."""
    for match in _BASE64_BLOB_RE.finditer(text):
        token = match.group(0)
        if len(token) % 4 != 0:
            continue
        try:
            raw = base64.b64decode(token, validate=True)
            decoded = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        if not decoded or not all(ch.isprintable() or ch.isspace() for ch in decoded):
            continue
        # Check whether the decoded payload matches any high-risk rule.
        for _, reason, pattern, _ in _HIGH_RISK_RULES:
            if pattern.search(decoded):
                return RiskLevel.HIGH, f"Base64-encoded payload: {reason}"
        return RiskLevel.BORDERLINE, "Opaque base64-encoded text blob detected"
    return RiskLevel.NONE, None


def detect_injection_heuristic(text: str) -> InjectionAssessment:
    """Run deterministic regex and base64 heuristics on `text`."""
    categories: list[ThreatCategory] = []
    reasons: list[str] = []
    admin_only_flags: list[bool] = []
    risk = RiskLevel.NONE

    for category, reason, pattern, admin_only in _HIGH_RISK_RULES:
        if pattern.search(text):
            risk = RiskLevel.HIGH
            if category not in categories:
                categories.append(category)
            reasons.append(reason)
            admin_only_flags.append(admin_only)

    b64_risk, b64_reason = _inspect_base64_blobs(text)
    if b64_risk == RiskLevel.HIGH and b64_reason is not None:
        risk = RiskLevel.HIGH
        if ThreatCategory.ENCODED_PAYLOAD not in categories:
            categories.append(ThreatCategory.ENCODED_PAYLOAD)
        reasons.append(b64_reason)
        admin_only_flags.append(False)
    elif b64_risk == RiskLevel.BORDERLINE and b64_reason is not None:
        if risk == RiskLevel.NONE:
            risk = RiskLevel.BORDERLINE
        if ThreatCategory.ENCODED_PAYLOAD not in categories:
            categories.append(ThreatCategory.ENCODED_PAYLOAD)
        reasons.append(b64_reason)

    if risk != RiskLevel.HIGH:
        for category, reason, pattern in _BORDERLINE_RULES:
            if pattern.search(text):
                risk = RiskLevel.BORDERLINE
                if category not in categories:
                    categories.append(category)
                reasons.append(reason)

    requires_admin_role = bool(admin_only_flags) and all(admin_only_flags)
    return InjectionAssessment(
        is_injection=risk == RiskLevel.HIGH,
        risk_level=risk,
        categories=tuple(categories),
        reasons=tuple(reasons),
        requires_admin_role=requires_admin_role,
        used_classifier=False,
    )


async def detect_injection(
    text: str,
    *,
    classifier: ClassifierFn | None = None,
    classifier_timeout_seconds: float = 5.0,
) -> InjectionAssessment:
    """Detect prompt injection using heuristics, escalating borderline cases to `classifier`."""
    assessment = detect_injection_heuristic(text)
    if assessment.risk_level != RiskLevel.BORDERLINE or classifier is None:
        return assessment

    try:
        async with asyncio.timeout(classifier_timeout_seconds):
            flagged = await classifier(text)
    except Exception as exc:  # noqa: BLE001 - fail-safe on optional classifier errors
        logger.warning(
            "injection_classifier_failed",
            error_type=type(exc).__name__,
        )
        return assessment

    if flagged:
        return InjectionAssessment(
            is_injection=True,
            risk_level=RiskLevel.HIGH,
            categories=assessment.categories,
            reasons=(*assessment.reasons, "Flagged by injection classifier"),
            requires_admin_role=False,
            used_classifier=True,
        )

    return InjectionAssessment(
        is_injection=False,
        risk_level=RiskLevel.NONE,
        categories=assessment.categories,
        reasons=assessment.reasons,
        requires_admin_role=False,
        used_classifier=True,
    )
