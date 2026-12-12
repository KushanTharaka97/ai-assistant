"""Unit tests for MCP EnterpriseDataStore, MCPClientWrapper resilience, and MCP tools."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from mcp_server.data_access import EnterpriseDataStore

from cb_assistant.domain import Department, Principal, Role
from cb_assistant.errors import AuthzError, MCPError, ToolTimeoutError
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.mcp_client import (
    CircuitBreaker,
    CircuitState,
    MCPClientWrapper,
    MCPEmployeeLookupTool,
    MCPIncidentRecordsTool,
    MCPServiceCatalogTool,
)
from cb_assistant.tools.registry import ToolRegistry

_ANALYST = Principal(user_id="u-analyst", role=Role.ANALYST, department=Department.PAYMENTS)
_VIEWER = Principal(user_id="u-viewer", role=Role.VIEWER, department=Department.PAYMENTS)


def test_enterprise_data_store_queries_sample_data() -> None:
    store = EnterpriseDataStore()

    payments_emps = store.search_employees(department="payments")
    assert len(payments_emps) >= 2
    assert all(e["department"] == "payments" for e in payments_emps)

    nuwan = store.search_employees(name="nuwan")
    assert len(nuwan) == 1
    assert nuwan[0]["employee_id"] == "E1001"

    svc = store.get_service("payment-orchestrator")
    assert svc is not None
    assert svc["owner"] == "Nuwan Perera"
    assert store.get_service("nonexistent-service") is None

    sev1_2026 = store.list_incidents(
        service="payment-orchestrator",
        severity="SEV1",
        since="2026-01-01",
    )
    assert len(sev1_2026) == 4
    assert all(inc["severity"] == "SEV1" for inc in sev1_2026)


class _FakeRemoteTool:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def ainvoke(self, args: dict[str, Any]) -> Any:
        self.calls.append(dict(args))
        return await self._handler(args)


async def test_mcp_client_retries_and_succeeds() -> None:
    attempts = 0

    async def flaky(args: dict[str, Any]) -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("transient connection reset")
        return '[{"employee_id": "E1001", "name": "Nuwan Perera"}]'

    remote = _FakeRemoteTool(flaky)

    async def loader() -> dict[str, Any]:
        return {"search_employees": remote}

    client = MCPClientWrapper(
        max_retries=2,
        retry_backoff_seconds=0.0,
        tools_loader=loader,
    )
    gateway = ToolGateway(ToolRegistry([MCPEmployeeLookupTool(client=client)]))

    res = await gateway.execute(_ANALYST, "mcp_employee_lookup", {"name": "Nuwan"})
    assert res.ok is True
    assert attempts == 3
    assert res.data == [{"employee_id": "E1001", "name": "Nuwan Perera"}]
    assert client.circuit_breaker.state is CircuitState.CLOSED


async def test_mcp_client_circuit_breaker_opens_and_recovers() -> None:
    now = 100.0

    def clock() -> float:
        return now

    should_fail = True

    async def handler(args: dict[str, Any]) -> Any:
        if should_fail:
            raise RuntimeError("down")
        return {"found": True, "service": {"name": args["name"]}}

    remote = _FakeRemoteTool(handler)

    async def loader() -> dict[str, Any]:
        return {"get_service": remote}

    breaker = CircuitBreaker(failure_threshold=3, reset_timeout_seconds=30.0, clock=clock)
    client = MCPClientWrapper(
        max_retries=0,
        retry_backoff_seconds=0.0,
        circuit_breaker=breaker,
        tools_loader=loader,
    )

    for _ in range(3):
        with pytest.raises(MCPError):
            await client.call_tool("get_service", {"name": "core-ledger"})

    assert breaker.state is CircuitState.OPEN

    # While open, calls fail fast without hitting the remote tool.
    call_count_before = len(remote.calls)
    with pytest.raises(MCPError) as exc_info:
        await client.call_tool("get_service", {"name": "core-ledger"})
    assert exc_info.value.code == "mcp_circuit_open"
    assert len(remote.calls) == call_count_before

    # Advance clock past 30s -> HALF_OPEN -> succeeds -> CLOSED.
    now += 31.0
    assert breaker.state is CircuitState.HALF_OPEN
    should_fail = False
    data = await client.call_tool("get_service", {"name": "core-ledger"})
    assert data["found"] is True
    assert breaker.state is CircuitState.CLOSED


async def test_mcp_client_timeout_raises_tool_timeout_error() -> None:
    async def slow(args: dict[str, Any]) -> Any:
        await asyncio.sleep(0.5)
        return []

    async def loader() -> dict[str, Any]:
        return {"list_incidents": _FakeRemoteTool(slow)}

    client = MCPClientWrapper(
        timeout_seconds=0.05,
        max_retries=1,
        retry_backoff_seconds=0.0,
        tools_loader=loader,
    )
    gateway = ToolGateway(ToolRegistry([MCPIncidentRecordsTool(client=client)]))

    with pytest.raises(ToolTimeoutError):
        await gateway.execute(_ANALYST, "mcp_incident_records", {"severity": "SEV1"})


async def test_mcp_tools_denied_for_viewer() -> None:
    gateway = ToolGateway(
        ToolRegistry(
            [
                MCPEmployeeLookupTool(),
                MCPServiceCatalogTool(),
                MCPIncidentRecordsTool(),
            ]
        )
    )
    with pytest.raises(AuthzError):
        await gateway.execute(_VIEWER, "mcp_service_catalog", {"name": "core-ledger"})
