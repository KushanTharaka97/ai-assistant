"""Shared pytest fixtures: principals per role and offline test settings.

Why: centralizes reusable RBAC principals and offline `Settings` so unit, integration,
and evaluation tests never rely on live API keys or duplicate boilerplate.

Task: T15  (see docs/todo/T15-*.md)
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from cb_assistant.config import Settings
from cb_assistant.domain import Department, Principal, Role


@pytest.fixture
def viewer_principal() -> Principal:
    """Standard Viewer principal (max clearance: INTERNAL)."""
    return Principal(user_id="viewer-test", role=Role.VIEWER, department=Department.CARDS)


@pytest.fixture
def analyst_principal() -> Principal:
    """Standard Analyst principal (max clearance: CONFIDENTIAL)."""
    return Principal(user_id="analyst-test", role=Role.ANALYST, department=Department.PAYMENTS)


@pytest.fixture
def admin_principal() -> Principal:
    """Standard Admin principal (max clearance: RESTRICTED)."""
    return Principal(user_id="admin-test", role=Role.ADMIN, department=Department.INFRASTRUCTURE)


@pytest.fixture
def offline_settings(tmp_path: Path) -> Settings:
    """Fully offline `Settings` pointing SQLite paths into `tmp_path`."""
    return Settings(
        google_api_key=SecretStr("test-google-key"),
        pinecone_api_key=SecretStr("test-pinecone-key"),
        jwt_secret=SecretStr("test-jwt-secret-key-at-least-32-bytes-long"),
        langsmith_tracing=False,
        langsmith_api_key=SecretStr(""),
        app_env="test",
        checkpoint_db=tmp_path / "checkpoints.sqlite",
        memory_db=tmp_path / "memory.sqlite",
    )
