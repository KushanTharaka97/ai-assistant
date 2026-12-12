"""Loads dummy JSON from data/mcp and implements query functions.

Why: separates enterprise dataset loading and filtering from the FastMCP transport layer
so query logic is deterministic and directly unit-testable without starting a server.

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

DEFAULT_MCP_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "mcp"


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}")
    return data


def _parse_iso_datetime(value: str) -> datetime:
    cleaned = value.strip()
    if len(cleaned) == 10:
        d = date.fromisoformat(cleaned)
        return datetime(d.year, d.month, d.day)
    return datetime.fromisoformat(cleaned)


class EnterpriseDataStore:
    """Read-only query facade over `data/mcp/{employees,services,incidents}.json`."""

    def __init__(self, data_dir: Path = DEFAULT_MCP_DATA_DIR) -> None:
        self._data_dir = data_dir

    def _employees(self) -> list[dict[str, Any]]:
        return _load_json_list(self._data_dir / "employees.json")

    def _services(self) -> list[dict[str, Any]]:
        return _load_json_list(self._data_dir / "services.json")

    def _incidents(self) -> list[dict[str, Any]]:
        return _load_json_list(self._data_dir / "incidents.json")

    def search_employees(
        self,
        *,
        name: str | None = None,
        department: str | None = None,
    ) -> list[dict[str, Any]]:
        """Filter employees by case-insensitive name substring and/or department."""
        name_q = name.strip().lower() if name else None
        dept_q = department.strip().lower() if department else None

        results: list[dict[str, Any]] = []
        for emp in self._employees():
            if name_q and name_q not in str(emp.get("name", "")).lower():
                continue
            if dept_q and dept_q != str(emp.get("department", "")).lower():
                continue
            results.append(emp)
        return results

    def get_service(self, name: str) -> dict[str, Any] | None:
        """Look up a service by exact (case-insensitive) name, falling back to substring."""
        query = name.strip().lower()
        if not query:
            return None

        services = self._services()
        for svc in services:
            if str(svc.get("name", "")).lower() == query:
                return svc
        for svc in services:
            if query in str(svc.get("name", "")).lower():
                return svc
        return None

    def list_incidents(
        self,
        *,
        service: str | None = None,
        severity: str | None = None,
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        """Filter incidents by service, severity, and/or `started_at >= since` (ISO date)."""
        service_q = service.strip().lower() if service else None
        severity_q = severity.strip().upper() if severity else None
        since_dt = _parse_iso_datetime(since) if since and since.strip() else None

        results: list[dict[str, Any]] = []
        for inc in self._incidents():
            if service_q and str(inc.get("service", "")).lower() != service_q:
                continue
            if severity_q and str(inc.get("severity", "")).upper() != severity_q:
                continue
            if since_dt is not None:
                started_raw = str(inc.get("started_at", ""))
                if not started_raw or _parse_iso_datetime(started_raw) < since_dt:
                    continue
            results.append(inc)
        return results
