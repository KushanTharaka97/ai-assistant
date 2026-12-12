"""Static validation tests for T16 Docker and Docker Compose deployment configuration.

Task: T16  (see docs/todo/T16-*.md)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dockerfile_is_slim_non_root_and_uses_pip_cache() -> None:
    dockerfile = (_REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in dockerfile
    assert "--mount=type=cache,target=/root/.cache/pip" in dockerfile
    assert "USER app" in dockerfile
    assert "TODO" not in dockerfile
    assert "COPY .env" not in dockerfile


def test_dockerignore_excludes_secrets_and_local_artifacts() -> None:
    ignore_lines = {
        line.strip()
        for line in (_REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (".env", ".git", ".venv", ".data/", "*.sqlite", "__pycache__/"):
        assert required in ignore_lines


def test_docker_compose_services_healthchecks_and_volumes() -> None:
    raw: dict[str, Any] = yaml.safe_load(
        (_REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )
    services = raw["services"]
    assert set(services.keys()) == {"mcp", "api", "ui"}

    # All 3 services define healthchecks
    for name in ("mcp", "api", "ui"):
        assert "healthcheck" in services[name]
        assert services[name]["healthcheck"]["test"]

    # Service-healthy dependency ordering: mcp -> api -> ui
    assert services["api"]["depends_on"]["mcp"]["condition"] == "service_healthy"
    assert services["ui"]["depends_on"]["api"]["condition"] == "service_healthy"

    # Secrets loaded via env_file and persistent volume mounted at /app/.data
    assert ".env" in services["api"]["env_file"]
    assert "appdata:/app/.data" in services["api"]["volumes"]
    assert "appdata" in raw["volumes"]
