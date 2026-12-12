"""Security layer package: PII redaction, injection detection, spotlighting, and output guards.

Why: centralize exports for all defence-in-depth security controls so API routes,
LangGraph nodes, and tool gateways share one consistent contract.

Task: T06  (see docs/todo/T06-*.md)
"""

from cb_assistant.security.citation_validator import (
    UNVERIFIED_FALLBACK_MESSAGE,
    CitationValidationResult,
    EvidenceRecord,
    extract_citations,
    validate_citations,
    validate_evidence_access,
)
from cb_assistant.security.content_sanitizer import (
    SPOTLIGHTING_SYSTEM_INSTRUCTION,
    SanitizedContent,
    sanitize_untrusted_text,
    spotlight_document,
    spotlight_tool_output,
)
from cb_assistant.security.injection import (
    ClassifierFn,
    InjectionAssessment,
    RiskLevel,
    ThreatCategory,
    detect_injection,
    detect_injection_heuristic,
)
from cb_assistant.security.input_guard import (
    MAX_INPUT_LENGTH,
    GuardAction,
    InputGuard,
    InputGuardResult,
)
from cb_assistant.security.output_guard import (
    BRAND_SAFETY_REFUSAL,
    POLICY_DISCLAIMER,
    OutputGuard,
    OutputGuardResult,
    OutputViolation,
)
from cb_assistant.security.pii import PIIKind, RedactionResult, contains_pii, luhn_check, redact_pii

__all__ = [
    "BRAND_SAFETY_REFUSAL",
    "CitationValidationResult",
    "ClassifierFn",
    "EvidenceRecord",
    "GuardAction",
    "InjectionAssessment",
    "InputGuard",
    "InputGuardResult",
    "MAX_INPUT_LENGTH",
    "OutputGuard",
    "OutputGuardResult",
    "OutputViolation",
    "PIIKind",
    "POLICY_DISCLAIMER",
    "RedactionResult",
    "RiskLevel",
    "SPOTLIGHTING_SYSTEM_INSTRUCTION",
    "SanitizedContent",
    "ThreatCategory",
    "UNVERIFIED_FALLBACK_MESSAGE",
    "contains_pii",
    "detect_injection",
    "detect_injection_heuristic",
    "extract_citations",
    "luhn_check",
    "redact_pii",
    "sanitize_untrusted_text",
    "spotlight_document",
    "spotlight_tool_output",
    "validate_citations",
    "validate_evidence_access",
]
