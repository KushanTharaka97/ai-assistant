"""PII / banking-identifier redaction (card PAN, account no, NIC, email, phone).

Why: customer identifiers must be stripped before prompts reach any LLM or log sink,
and before final responses leave the API, preventing accidental PII leakage.

Task: T06  (see docs/todo/T06-*.md)
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class PIIKind(StrEnum):
    """Categories of sensitive banking and personal identifiers redacted by CB-Assist."""

    PAN = "PAN"
    NIC = "NIC"
    ACCOUNT_NO = "ACCOUNT_NO"
    EMAIL = "EMAIL"
    PHONE = "PHONE"


class RedactionResult(BaseModel):
    """Immutable outcome of running PII redaction over a text payload."""

    model_config = ConfigDict(frozen=True)

    text: str
    redacted_kinds: tuple[PIIKind, ...] = ()
    redaction_count: int = 0

    @property
    def had_pii(self) -> bool:
        """Return `True` if at least one PII token was redacted."""
        return self.redaction_count > 0


# Card PAN candidate: 13 to 19 digits with optional single space or hyphen separators.
_PAN_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

# Sri Lankan National Identity Card:
# - Old format: 9 digits followed by V or X (case-insensitive)
# - New format: 12 digits starting with birth century 19xx or 20xx
_NIC_OLD_RE = re.compile(r"(?<!\d)\d{9}[vVxX]\b")
_NIC_NEW_RE = re.compile(r"(?<!\d)(?:19|20)\d{10}(?!\d)")

# Email address.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Phone numbers (Sri Lankan mobile/landline + general international E.164-like formats).
_PHONE_RE = re.compile(
    r"(?:"
    r"(?:\+94|0094)[\s-]?\d{2}[\s-]?\d{3}[\s-]?\d{4}\b"
    r"|\b0(?:7[0-9]|11|2[134567]|3[12345678]|4[157]|5[12457]|6[3567]|81|91)[\s-]?\d{3}[\s-]?\d{4}\b"
    r"|\+\d{1,3}[\s-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{4}\b"
    r")"
)

# Account numbers / IBANs anchored by banking keywords so benign numbers stay intact.
_ACCOUNT_KEYWORD_RE = re.compile(
    r"(?i)(\b(?:account(?:\s+(?:no\.?|number|#))?|acct\.?(?:\s*no\.?)?|a/c(?:\s*no\.?)?|iban)"
    r"\s*[:#-]?\s*)"
    r"([A-Z]{2}\d{2}[A-Z0-9]{10,30}|\d[\d -]{7,17}\d)\b"
)


def luhn_check(digits: str) -> bool:
    """Validate a numeric string using the Luhn checksum (ISO/IEC 7812)."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _placeholder(kind: PIIKind) -> str:
    return f"[REDACTED:{kind.value}]"


def redact_pii(text: str) -> RedactionResult:
    """Redact card PANs (Luhn-verified), NICs, account numbers, emails, and phones.

    Why order matters: PANs are checked before NIC/account numbers so 16-digit cards
    are never partially matched by shorter numeric patterns.
    """
    if not text:
        return RedactionResult(text=text)

    found: list[PIIKind] = []
    count = 0

    def _record(kind: PIIKind) -> str:
        nonlocal count
        count += 1
        if kind not in found:
            found.append(kind)
        return _placeholder(kind)

    # 1. Card PANs (Luhn validated)
    def _replace_pan(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if luhn_check(digits):
            return _record(PIIKind.PAN)
        return raw

    result = _PAN_CANDIDATE_RE.sub(_replace_pan, text)

    # 2. Email addresses
    result = _EMAIL_RE.sub(lambda _: _record(PIIKind.EMAIL), result)

    # 3. Sri Lankan NICs (old and new formats)
    result = _NIC_OLD_RE.sub(lambda _: _record(PIIKind.NIC), result)
    result = _NIC_NEW_RE.sub(lambda _: _record(PIIKind.NIC), result)

    # 4. Phone numbers
    result = _PHONE_RE.sub(lambda _: _record(PIIKind.PHONE), result)

    # 5. Keyword-anchored account numbers / IBANs (preserve the prefix label)
    def _replace_account(match: re.Match[str]) -> str:
        prefix = match.group(1)
        return f"{prefix}{_record(PIIKind.ACCOUNT_NO)}"

    result = _ACCOUNT_KEYWORD_RE.sub(_replace_account, result)

    return RedactionResult(
        text=result,
        redacted_kinds=tuple(found),
        redaction_count=count,
    )


def contains_pii(text: str) -> bool:
    """Return `True` if `text` contains any detectable PII token."""
    return redact_pii(text).had_pii
