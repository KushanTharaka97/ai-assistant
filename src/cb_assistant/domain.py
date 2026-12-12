"""Shared domain enums and immutable models used across auth, retrieval, and agents.

Why: keep security-critical types (`Role`, ordered `AccessLevel`, `Principal`) and
attribution models (`Citation`) in one dependency-free module so every layer agrees
on exact vocabulary and access ordering.

Task: T01  (see docs/todo/T01-*.md)
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Role(StrEnum):
    """RBAC roles carried on a verified JWT `Principal`."""

    VIEWER = "viewer"
    ANALYST = "analyst"
    ADMIN = "admin"


_ACCESS_ORDER: dict[str, int] = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "restricted": 3,
}


class AccessLevel(StrEnum):
    """Document classification levels with explicit sensitivity ordering.

    Ordering is `PUBLIC < INTERNAL < CONFIDENTIAL < RESTRICTED`, overriding
    lexicographic `str` comparison so RBAC checks cannot accidentally compare
    alphabetically.
    """

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"

    @property
    def rank(self) -> int:
        """Numeric sensitivity rank (0 = public, 3 = restricted)."""
        return _ACCESS_ORDER[self.value]

    def __lt__(self, other: object) -> bool:
        if isinstance(other, AccessLevel):
            return self.rank < other.rank
        return NotImplemented

    def __le__(self, other: object) -> bool:
        if isinstance(other, AccessLevel):
            return self.rank <= other.rank
        return NotImplemented

    def __gt__(self, other: object) -> bool:
        if isinstance(other, AccessLevel):
            return self.rank > other.rank
        return NotImplemented

    def __ge__(self, other: object) -> bool:
        if isinstance(other, AccessLevel):
            return self.rank >= other.rank
        return NotImplemented

    @classmethod
    def up_to(cls, max_level: AccessLevel) -> list[AccessLevel]:
        """Return all access levels at or below `max_level`, ordered least to most sensitive."""
        return [level for level in cls if level <= max_level]


class DocumentType(StrEnum):
    """Document categories matching the corpus directories and Pinecone namespaces."""

    ARCHITECTURE = "architecture"
    INCIDENT = "incident"
    MEETING_NOTES = "meeting_notes"
    POLICY = "policy"
    PRODUCT_SPEC = "product_spec"
    RUNBOOK = "runbook"


class Department(StrEnum):
    """Bank departments matching document metadata."""

    CARDS = "cards"
    COMPLIANCE = "compliance"
    CORE_BANKING = "core_banking"
    DIGITAL_BANKING = "digital_banking"
    INFRASTRUCTURE = "infrastructure"
    PAYMENTS = "payments"
    SECURITY = "security"


class Principal(BaseModel):
    """Authenticated caller identity extracted exclusively from a verified JWT."""

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    role: Role
    department: Department


class Citation(BaseModel):
    """Source attribution pointing to a specific document section and retrieval score."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    section: str = Field(min_length=1)
    score: float
