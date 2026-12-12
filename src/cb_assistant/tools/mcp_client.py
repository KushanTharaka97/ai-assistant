"""MCP client (langchain-mcp-adapters) with timeout, retry, circuit breaker.

Why: isolates calls to the external MCP server behind per-call timeouts, bounded retries,
and a circuit breaker (opens after 3 consecutive failures for 30s) so an unresponsive MCP
server degrades gracefully without stalling the LangGraph runtime.

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any, ClassVar

import structlog
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.auth.rbac import Permission
from cb_assistant.config import Settings, get_settings
from cb_assistant.domain import Principal
from cb_assistant.errors import MCPError, ToolTimeoutError
from cb_assistant.resilience import check_fault_injection
from cb_assistant.tools.base import BaseTool, ToolRisk

logger = structlog.get_logger(__name__)

DEFAULT_MCP_URL = "http://localhost:8001/mcp"
DEFAULT_MCP_TIMEOUT_SECONDS = 5.0
DEFAULT_MCP_MAX_RETRIES = 2
DEFAULT_CIRCUIT_FAILURE_THRESHOLD = 3
DEFAULT_CIRCUIT_RESET_SECONDS = 30.0

RemoteToolLoader = Callable[[], Awaitable[dict[str, Any]]]


class CircuitState(StrEnum):
    """States of the MCP circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Opens after `failure_threshold` consecutive failures and resets after `reset_timeout`."""

    def __init__(
        self,
        *,
        failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        reset_timeout_seconds: float = DEFAULT_CIRCUIT_RESET_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._reset_timeout_seconds = reset_timeout_seconds
        self._clock = clock
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        if self._opened_at is None:
            return CircuitState.CLOSED
        if (self._clock() - self._opened_at) >= self._reset_timeout_seconds:
            return CircuitState.HALF_OPEN
        return CircuitState.OPEN

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def ensure_available(self) -> None:
        """Raise `MCPError` immediately if the circuit is currently OPEN."""
        if self.state is CircuitState.OPEN:
            raise MCPError(
                "MCP circuit breaker is open due to repeated failures; retry later.",
                code="mcp_circuit_open",
            )

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._failure_threshold:
            self._opened_at = self._clock()


def _normalize_mcp_output(raw: Any) -> Any:
    """Normalize LangChain MCP tool responses (JSON strings or content blocks) into Python data."""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict) and "text" in raw[0]:
        return _normalize_mcp_output(raw[0]["text"])
    return raw


class MCPClientWrapper:
    """Resilient async wrapper over `MultiServerMCPClient` (timeout, 2 retries, circuit breaker)."""

    def __init__(
        self,
        *,
        server_url: str | None = None,
        settings: Settings | None = None,
        timeout_seconds: float = DEFAULT_MCP_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MCP_MAX_RETRIES,
        retry_backoff_seconds: float = 0.2,
        circuit_breaker: CircuitBreaker | None = None,
        tools_loader: RemoteToolLoader | None = None,
    ) -> None:
        self._server_url = server_url
        self._settings = settings
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self._circuit = circuit_breaker or CircuitBreaker()
        self._tools_loader = tools_loader
        self._cached_tools: dict[str, Any] | None = None

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._circuit

    def _resolve_url(self) -> str:
        if self._server_url is not None:
            return self._server_url
        if self._settings is not None:
            return self._settings.mcp_server_url
        try:
            return get_settings().mcp_server_url
        except Exception:
            return DEFAULT_MCP_URL

    async def _load_tools(self) -> dict[str, Any]:
        if self._cached_tools is not None:
            return self._cached_tools
        if self._tools_loader is not None:
            self._cached_tools = await self._tools_loader()
            return self._cached_tools

        client = MultiServerMCPClient(
            {
                "enterprise-data": {
                    "transport": "streamable_http",
                    "url": self._resolve_url(),
                }
            }
        )
        tools = await client.get_tools()
        self._cached_tools = {tool.name: tool for tool in tools}
        return self._cached_tools

    async def call_tool(self, remote_tool_name: str, args: dict[str, Any]) -> Any:
        """Invoke a remote MCP tool with timeout, retries, and circuit-breaker protection."""
        self._circuit.ensure_available()
        try:
            check_fault_injection("mcp", settings=self._settings)
        except MCPError:
            self._circuit.record_failure()
            raise

        last_exc: Exception | None = None
        total_attempts = 1 + self._max_retries

        for attempt in range(1, total_attempts + 1):
            try:
                async with asyncio.timeout(self._timeout_seconds):
                    tools = await self._load_tools()
                    remote_tool = tools.get(remote_tool_name)
                    if remote_tool is None:
                        raise MCPError(f"Remote MCP tool '{remote_tool_name}' not found.")
                    raw = await remote_tool.ainvoke(args)
                self._circuit.record_success()
                return _normalize_mcp_output(raw)
            except TimeoutError as exc:
                last_exc = exc
                self._cached_tools = None
                logger.warning(
                    "mcp.call_timeout",
                    remote_tool=remote_tool_name,
                    attempt=attempt,
                    max_attempts=total_attempts,
                )
            except MCPError as exc:
                last_exc = exc
                self._cached_tools = None
                logger.warning(
                    "mcp.call_error",
                    remote_tool=remote_tool_name,
                    attempt=attempt,
                    error=str(exc),
                )
            except Exception as exc:
                last_exc = exc
                self._cached_tools = None
                logger.warning(
                    "mcp.call_failed",
                    remote_tool=remote_tool_name,
                    attempt=attempt,
                    error=type(exc).__name__,
                )

            if attempt < total_attempts and self._retry_backoff_seconds > 0:
                await asyncio.sleep(self._retry_backoff_seconds * attempt)

        self._circuit.record_failure()
        if isinstance(last_exc, TimeoutError):
            raise ToolTimeoutError(
                f"MCP tool '{remote_tool_name}' timed out after {total_attempts} attempts."
            ) from last_exc
        if isinstance(last_exc, MCPError):
            raise last_exc
        raise MCPError(
            f"MCP tool '{remote_tool_name}' failed after {total_attempts} attempts: "
            f"{type(last_exc).__name__ if last_exc else 'unknown'}"
        ) from last_exc


class EmployeeLookupArgs(BaseModel):
    """Arguments for `mcp_employee_lookup`."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=200)
    department: str | None = Field(default=None, max_length=100)


class ServiceCatalogArgs(BaseModel):
    """Arguments for `mcp_service_catalog`."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)


class IncidentRecordsArgs(BaseModel):
    """Arguments for `mcp_incident_records`."""

    model_config = ConfigDict(extra="forbid")

    service: str | None = Field(default=None, max_length=200)
    severity: str | None = Field(default=None, max_length=20)
    since: str | None = Field(default=None, max_length=40)


class MCPEmployeeLookupTool(BaseTool):
    """Analyst+ tool querying the enterprise employee directory via MCP."""

    name: ClassVar[str] = "mcp_employee_lookup"
    description: ClassVar[str] = "Search the employee directory by name and/or department."
    args_schema: ClassVar[type[BaseModel]] = EmployeeLookupArgs
    required_permission: ClassVar[Permission] = Permission.MCP_TOOLS
    risk_level: ClassVar[ToolRisk] = ToolRisk.LOW
    requires_hitl: ClassVar[bool] = False

    def __init__(self, client: MCPClientWrapper | None = None) -> None:
        self._client = client or MCPClientWrapper()

    async def run(self, principal: Principal, args: BaseModel) -> Any:
        params = EmployeeLookupArgs.model_validate(args)
        payload = {k: v for k, v in params.model_dump().items() if v is not None}
        return await self._client.call_tool("search_employees", payload)


class MCPServiceCatalogTool(BaseTool):
    """Analyst+ tool querying the enterprise service catalog via MCP."""

    name: ClassVar[str] = "mcp_service_catalog"
    description: ClassVar[str] = "Look up service ownership, tier, and on-call rotation by name."
    args_schema: ClassVar[type[BaseModel]] = ServiceCatalogArgs
    required_permission: ClassVar[Permission] = Permission.MCP_TOOLS
    risk_level: ClassVar[ToolRisk] = ToolRisk.LOW
    requires_hitl: ClassVar[bool] = False

    def __init__(self, client: MCPClientWrapper | None = None) -> None:
        self._client = client or MCPClientWrapper()

    async def run(self, principal: Principal, args: BaseModel) -> Any:
        params = ServiceCatalogArgs.model_validate(args)
        return await self._client.call_tool("get_service", {"name": params.name})


class MCPIncidentRecordsTool(BaseTool):
    """Analyst+ tool querying structured incident records via MCP."""

    name: ClassVar[str] = "mcp_incident_records"
    description: ClassVar[str] = (
        "List enterprise incidents filtered by service, severity, and/or ISO date (`since`)."
    )
    args_schema: ClassVar[type[BaseModel]] = IncidentRecordsArgs
    required_permission: ClassVar[Permission] = Permission.MCP_TOOLS
    risk_level: ClassVar[ToolRisk] = ToolRisk.LOW
    requires_hitl: ClassVar[bool] = False

    def __init__(self, client: MCPClientWrapper | None = None) -> None:
        self._client = client or MCPClientWrapper()

    async def run(self, principal: Principal, args: BaseModel) -> Any:
        params = IncidentRecordsArgs.model_validate(args)
        payload = {k: v for k, v in params.model_dump().items() if v is not None}
        return await self._client.call_tool("list_incidents", payload)
