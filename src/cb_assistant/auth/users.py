"""Hardcoded user store loaded from data/users.json (Option A).

Why: provides deterministic demo authentication for local development and evaluation
using constant-time password verification and `hashlib.scrypt` hashing support,
without leaking passwords into logs or errors.

Task: T03  (see docs/todo/T03-*.md)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from functools import lru_cache
from pathlib import Path

import structlog
from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.domain import Department, Principal, Role

logger = structlog.get_logger(__name__)

_DEFAULT_USERS_PATH = Path(__file__).resolve().parents[3] / "data" / "users.json"
_SCRYPT_PREFIX = "scrypt$"
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


class UserRecord(BaseModel):
    """Immutable user entry loaded from `data/users.json`."""

    model_config = ConfigDict(frozen=True)

    username: str = Field(min_length=1)
    password: str = Field(min_length=1)
    role: Role
    full_name: str = Field(min_length=1)
    department: Department

    def to_principal(self) -> Principal:
        """Convert this user record into a JWT-compatible `Principal`."""
        return Principal(
            user_id=self.username,
            role=self.role,
            department=self.department,
        )


class _UsersFile(BaseModel):
    users: list[UserRecord]


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    """Hash a plaintext password using `hashlib.scrypt` with a random 16-byte salt.

    Format: `scrypt$<salt_hex>$<derived_key_hex>`.
    """
    actual_salt = salt if salt is not None else secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=actual_salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"{_SCRYPT_PREFIX}{actual_salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_secret: str) -> bool:
    """Verify a password against either an `scrypt$...` hash or a demo plaintext value.

    Always compares using `hmac.compare_digest` to avoid timing side channels.
    """
    if stored_secret.startswith(_SCRYPT_PREFIX):
        parts = stored_secret.split("$")
        if len(parts) != 3:
            return False
        try:
            salt = bytes.fromhex(parts[1])
            expected = bytes.fromhex(parts[2])
        except ValueError:
            return False
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=_SCRYPT_N,
            r=_SCRYPT_R,
            p=_SCRYPT_P,
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)

    return hmac.compare_digest(password.encode("utf-8"), stored_secret.encode("utf-8"))


class UserStore:
    """In-memory lookup and authentication store backed by `data/users.json`."""

    def __init__(self, users: list[UserRecord]) -> None:
        self._users: dict[str, UserRecord] = {user.username: user for user in users}

    @classmethod
    def from_file(cls, path: Path | None = None) -> UserStore:
        """Load and validate user records from a JSON file."""
        target = path if path is not None else _DEFAULT_USERS_PATH
        raw = json.loads(target.read_text(encoding="utf-8"))
        parsed = _UsersFile.model_validate(raw)
        return cls(parsed.users)

    def get(self, username: str) -> UserRecord | None:
        """Return the `UserRecord` for `username`, or `None` if not found."""
        return self._users.get(username)

    def authenticate(self, username: str, password: str) -> Principal | None:
        """Verify credentials and return a `Principal`, or `None` on failure.

        Performs a constant-time dummy comparison even when the username is unknown
        to reduce user-enumeration timing signals.
        """
        record = self._users.get(username)
        if record is None:
            hmac.compare_digest(password.encode("utf-8"), b"")
            logger.info("auth.login_failed", username=username, reason="unknown_user")
            return None

        if not verify_password(password, record.password):
            logger.info("auth.login_failed", username=username, reason="invalid_password")
            return None

        principal = record.to_principal()
        logger.info(
            "auth.login_succeeded",
            user_id=principal.user_id,
            role=principal.role.value,
            department=principal.department.value,
        )
        return principal


@lru_cache(maxsize=1)
def get_user_store() -> UserStore:
    """Return the cached singleton `UserStore` loaded from `data/users.json`."""
    return UserStore.from_file()


def authenticate_user(username: str, password: str) -> Principal | None:
    """Authenticate a user against the default `UserStore`."""
    return get_user_store().authenticate(username, password)
