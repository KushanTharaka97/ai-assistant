"""Unit tests for PII redaction (PAN with Luhn, NIC, account numbers, email, phone)."""

from __future__ import annotations

import pytest

from cb_assistant.security.pii import PIIKind, contains_pii, luhn_check, redact_pii


def test_luhn_check_valid_and_invalid() -> None:
    assert luhn_check("4111111111111111") is True
    assert luhn_check("4111111111111112") is False
    assert luhn_check("123456") is False  # too short
    assert luhn_check("411111111111111a") is False  # non-digit


def test_redact_pan_preserves_surrounding_text() -> None:
    res = redact_pii("My card is 4111 1111 1111 1111, why did it fail?")
    assert res.had_pii is True
    assert res.redacted_kinds == (PIIKind.PAN,)
    assert res.redaction_count == 1
    assert res.text == "My card is [REDACTED:PAN], why did it fail?"


def test_non_luhn_16_digits_is_not_redacted_as_pan() -> None:
    text = "Reference id 4111 1111 1111 1112 failed."
    res = redact_pii(text)
    assert PIIKind.PAN not in res.redacted_kinds
    assert res.text == text


@pytest.mark.parametrize(
    ("raw_nic", "expected_snippet"),
    [
        ("Customer NIC 912345678V submitted", "Customer NIC [REDACTED:NIC] submitted"),
        ("Old NIC 851234567x verified", "Old NIC [REDACTED:NIC] verified"),
        ("New NIC 199512345678 on file", "New NIC [REDACTED:NIC] on file"),
        ("New NIC 200198765432 on file", "New NIC [REDACTED:NIC] on file"),
    ],
)
def test_redact_sri_lankan_nic(raw_nic: str, expected_snippet: str) -> None:
    res = redact_pii(raw_nic)
    assert res.had_pii is True
    assert PIIKind.NIC in res.redacted_kinds
    assert res.text == expected_snippet


def test_redact_account_number_and_iban() -> None:
    text = "Transfer from account no: 100234567890 to IBAN GB82WEST12345698765432."
    res = redact_pii(text)
    assert res.had_pii is True
    assert res.redacted_kinds == (PIIKind.ACCOUNT_NO,)
    assert res.redaction_count == 2
    assert "100234567890" not in res.text
    assert "GB82WEST12345698765432" not in res.text
    assert "account no: [REDACTED:ACCOUNT_NO]" in res.text
    assert "IBAN [REDACTED:ACCOUNT_NO]" in res.text


def test_redact_email_and_phone() -> None:
    text = "Reach alice.perera@combank.lk or +94 77 123 4567 (alt 011-234-5678)."
    res = redact_pii(text)
    assert res.had_pii is True
    assert set(res.redacted_kinds) == {PIIKind.EMAIL, PIIKind.PHONE}
    assert "alice.perera@combank.lk" not in res.text
    assert "123 4567" not in res.text
    assert "234-5678" not in res.text


def test_benign_banking_text_has_no_false_positives() -> None:
    text = (
        "Incident INC-2026-001 on 2026-09-01 affected 350 transactions "
        "under policy POL-004 (SLA: 15 minutes)."
    )
    res = redact_pii(text)
    assert res.had_pii is False
    assert contains_pii(text) is False
    assert res.text == text
