"""Unit tests for user store authentication, scrypt password hashing, and HS256 JWTs.

Task: T03  (see docs/todo/T03-*.md)
"""

from __future__ import annotations

import json
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest
from pydantic import SecretStr

from cb_assistant.auth.jwt import JWT_ALGORITHM, create_access_token, decode_access_token
from cb_assistant.auth.users import UserStore, hash_password, verify_password
from cb_assistant.config import Settings
from cb_assistant.domain import Department, Principal, Role
from cb_assistant.errors import AuthzError

_DEFAULT_TEST_KEY = secrets.token_hex(32)


def _make_settings(signing_key: str | None = None) -> Settings:
    return Settings(
        google_api_key=SecretStr("test-google-key"),
        pinecone_api_key=SecretStr("test-pinecone-key"),
        jwt_secret=SecretStr(signing_key or _DEFAULT_TEST_KEY),
        jwt_ttl_minutes=30,
    )


class TestUsersAndScrypt:
    def test_load_demo_users_and_authenticate(self) -> None:
        store = UserStore.from_file()

        principal = store.authenticate("kasun.analyst", "Analyst#2026")
        assert principal is not None
        assert principal.user_id == "kasun.analyst"
        assert principal.role is Role.ANALYST
        assert principal.department is Department.PAYMENTS

        assert store.authenticate("kasun.analyst", "wrong-credential") is None
        assert store.authenticate("nonexistent.user", "Analyst#2026") is None

    def test_scrypt_hash_and_verify(self, tmp_path: Path) -> None:
        hashed = hash_password("SecretValue#2026")
        assert hashed.startswith("scrypt$")
        assert verify_password("SecretValue#2026", hashed) is True
        assert verify_password("DifferentValue#2026", hashed) is False
        assert verify_password("SecretValue#2026", "scrypt$malformed") is False
        assert verify_password("SecretValue#2026", "scrypt$zzzz$1234") is False

        users_file = tmp_path / "users.json"
        users_file.write_text(
            json.dumps(
                {
                    "users": [
                        {
                            "username": "hashed.admin",
                            "password": hashed,
                            "role": "admin",
                            "full_name": "Hashed Admin",
                            "department": "security",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        store = UserStore.from_file(users_file)
        principal = store.authenticate("hashed.admin", "SecretValue#2026")
        assert principal == Principal(
            user_id="hashed.admin",
            role=Role.ADMIN,
            department=Department.SECURITY,
        )
        assert store.authenticate("hashed.admin", "wrong") is None


class TestJWT:
    def test_round_trip_claims(self) -> None:
        settings = _make_settings()
        principal = Principal(
            user_id="nimali.viewer",
            role=Role.VIEWER,
            department=Department.DIGITAL_BANKING,
        )

        token = create_access_token(principal, settings=settings)
        decoded = decode_access_token(token, settings=settings)
        assert decoded == principal

        raw_claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[JWT_ALGORITHM],
        )
        assert raw_claims["sub"] == "nimali.viewer"
        assert raw_claims["role"] == "viewer"
        assert raw_claims["dept"] == "digital_banking"
        assert "exp" in raw_claims

    def test_expired_token_rejected(self) -> None:
        settings = _make_settings()
        principal = Principal(
            user_id="admin.root",
            role=Role.ADMIN,
            department=Department.SECURITY,
        )
        past = datetime.now(UTC) - timedelta(minutes=120)
        token = create_access_token(principal, settings=settings, ttl_minutes=5, now=past)

        with pytest.raises(AuthzError) as exc_info:
            decode_access_token(token, settings=settings)
        assert exc_info.value.code == "token_expired"

    def test_tampered_signature_rejected(self) -> None:
        settings_a = _make_settings("secret-a-32-bytes-minimum-length-0001")
        settings_b = _make_settings("secret-b-32-bytes-minimum-length-0002")
        principal = Principal(
            user_id="kasun.analyst",
            role=Role.ANALYST,
            department=Department.PAYMENTS,
        )

        token = create_access_token(principal, settings=settings_a)
        with pytest.raises(AuthzError) as exc_info:
            decode_access_token(token, settings=settings_b)
        assert exc_info.value.code == "invalid_token"

    def test_missing_required_claim_rejected(self) -> None:
        settings = _make_settings()
        bad_token = jwt.encode(
            {
                "sub": "kasun.analyst",
                "role": "analyst",
                # missing dept
                "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
            },
            settings.jwt_secret.get_secret_value(),
            algorithm=JWT_ALGORITHM,
        )

        with pytest.raises(AuthzError) as exc_info:
            decode_access_token(bad_token, settings=settings)
        assert exc_info.value.code == "invalid_token"

    def test_invalid_role_claim_rejected(self) -> None:
        settings = _make_settings()
        bad_token = jwt.encode(
            {
                "sub": "kasun.analyst",
                "role": "superadmin",
                "dept": "payments",
                "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
            },
            settings.jwt_secret.get_secret_value(),
            algorithm=JWT_ALGORITHM,
        )

        with pytest.raises(AuthzError) as exc_info:
            decode_access_token(bad_token, settings=settings)
        assert exc_info.value.code == "invalid_token_claims"
