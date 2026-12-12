"""ToolGateway: single path to execute tools (authz, validation, timeout, audit, HITL).

Why: centralizes security enforcement (allowlist, RBAC, Pydantic schema validation,
HITL gating, timeouts, untrusted output sanitization, audit logging, and LangSmith spans)
so agents never invoke tool functions directly.

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from typing import Any

import structlog
from langsmith import traceable
from pydantic import BaseModel, ValidationError

from cb_assistant.auth.rbac import can_use_tool, has_permission, requires_hitl
from cb_assistant.config import Settings, get_settings
from cb_assistant.domain import Principal
from cb_assistant.errors import AuthzError, CBError, InvalidRequest, MCPError, ToolTimeoutError
from cb_assistant.observability.audit import AuditEvent, AuditLogger, AuditOutcome
from cb_assistant.observability.langsmith import redact_trace_payload
from cb_assistant.tools.base import (
    BaseTool,
    ToolResult,
    sanitize_tool_output,
    wrap_untrusted_output,
)
from cb_assistant.tools.registry import ToolRegistry

logger = structlog.get_logger(__name__)

DEFAULT_TOOL_TIMEOUT_SECONDS = 15.0


class ToolGateway:
    """Single audited, authorized, validated, time-limited entry point for all tool calls."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        audit_logger: AuditLogger | None = None,
        settings: Settings | None = None,
        default_timeout_seconds: float | None = None,
        enable_tracing: bool | None = None,
    ) -> None:
        self._registry = registry
        self._audit = audit_logger or AuditLogger()
        self._settings = settings
        self._default_timeout_seconds = default_timeout_seconds
        self._enable_tracing = enable_tracing

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def audit_logger(self) -> AuditLogger:
        return self._audit

    def _resolve_timeout(self, tool: BaseTool) -> float:
        if tool.timeout_seconds is not None:
            return tool.timeout_seconds
        if self._default_timeout_seconds is not None:
            return self._default_timeout_seconds
        if self._settings is not None:
            return self._settings.tool_timeout_seconds
        try:
            return get_settings().tool_timeout_seconds
        except Exception:
            return DEFAULT_TOOL_TIMEOUT_SECONDS

    def _should_trace(self) -> bool:
        if self._enable_tracing is not None:
            return self._enable_tracing
        if self._settings is not None:
            return bool(
                self._settings.langsmith_tracing
                and self._settings.langsmith_api_key.get_secret_value()
            )
        return False

    async def _audit_event(
        self,
        *,
        principal: Principal,
        tool_name: str,
        outcome: AuditOutcome,
        args_summary: dict[str, Any],
        latency_ms: float | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        event = AuditEvent(
            event_type="authz_decision"
            if outcome in ("denied", "hitl_required")
            else "tool_execution",
            user_id=principal.user_id,
            role=principal.role.value,
            department=principal.department.value,
            tool_name=tool_name or "<empty>",
            outcome=outcome,
            latency_ms=latency_ms,
            args_summary=args_summary,
            error_code=error_code,
            request_id=request_id,
        )
        await self._audit.record(event)

    async def _run_tool(
        self,
        tool: BaseTool,
        principal: Principal,
        validated_args: BaseModel,
    ) -> Any:
        if not self._should_trace():
            return await tool.run(principal, validated_args)

        @traceable(
            run_type="tool",
            name=tool.name,
            process_inputs=redact_trace_payload,
            process_outputs=redact_trace_payload,
        )
        async def _traced_run(
            *,
            user_id: str,
            role: str,
            args: dict[str, Any],
        ) -> Any:
            return await tool.run(principal, validated_args)

        return await _traced_run(
            user_id=principal.user_id,
            role=principal.role.value,
            args=validated_args.model_dump(mode="json"),
        )

    async def execute(
        self,
        principal: Principal,
        tool_name: str,
        args: Mapping[str, Any] | BaseModel | None = None,
        *,
        hitl_approved: bool = False,
        request_id: str | None = None,
    ) -> ToolResult:
        """Execute a tool through the full 8-step security & observability pipeline."""
        normalized_name = tool_name.strip().lower()
        raw_args: dict[str, Any] = (
            args.model_dump()
            if isinstance(args, BaseModel)
            else dict(args)
            if args is not None
            else {}
        )

        # 1. Tool exists in registry (allowlist)
        tool = self._registry.get(normalized_name)
        if tool is None:
            await self._audit_event(
                principal=principal,
                tool_name=normalized_name,
                outcome="denied",
                args_summary=raw_args,
                error_code="tool_not_allowed",
                request_id=request_id,
            )
            raise AuthzError(
                f"Tool '{normalized_name}' is not registered in the allowlist.",
                code="tool_not_allowed",
            )

        # 2. Role has permission (fail-closed: must pass both RBAC matrix and tool declaration)
        if not (
            can_use_tool(principal.role, tool.name)
            and has_permission(principal.role, tool.required_permission)
        ):
            await self._audit_event(
                principal=principal,
                tool_name=tool.name,
                outcome="denied",
                args_summary=raw_args,
                error_code="authz_error",
                request_id=request_id,
            )
            raise AuthzError(
                f"Role '{principal.role.value}' is not authorized to invoke tool '{tool.name}'."
            )

        # 3. Pydantic-validate args
        try:
            validated_args = tool.args_schema.model_validate(raw_args)
        except ValidationError as exc:
            error_fields = [
                {"loc": ".".join(str(p) for p in err.get("loc", ())), "type": err.get("type", "")}
                for err in exc.errors()
            ]
            logger.warning(
                "tool.invalid_args",
                tool_name=tool.name,
                error_fields=error_fields,
                request_id=request_id,
            )
            await self._audit_event(
                principal=principal,
                tool_name=tool.name,
                outcome="invalid_args",
                args_summary=raw_args,
                error_code="invalid_request",
                request_id=request_id,
            )
            raise InvalidRequest(f"Invalid arguments for tool '{tool.name}': {exc}") from exc

        # 4. Risk / HITL check
        if (tool.requires_hitl or requires_hitl(tool.name)) and not hitl_approved:
            await self._audit_event(
                principal=principal,
                tool_name=tool.name,
                outcome="hitl_required",
                args_summary=validated_args.model_dump(mode="json"),
                error_code="hitl_required",
                request_id=request_id,
            )
            raise AuthzError(
                f"Tool '{tool.name}' requires human-in-the-loop approval before execution.",
                code="hitl_required",
                user_message="This action requires explicit administrator approval.",
            )

        # 5 & 6. Timeout + Execute (+ LangSmith span when tracing enabled)
        timeout_seconds = self._resolve_timeout(tool)
        started_at = time.perf_counter()
        try:
            async with asyncio.timeout(timeout_seconds):
                raw_output = await self._run_tool(tool, principal, validated_args)
        except TimeoutError as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            await self._audit_event(
                principal=principal,
                tool_name=tool.name,
                outcome="timeout",
                args_summary=validated_args.model_dump(mode="json"),
                latency_ms=latency_ms,
                error_code="tool_timeout",
                request_id=request_id,
            )
            raise ToolTimeoutError(
                f"Tool '{tool.name}' timed out after {timeout_seconds:.1f}s."
            ) from exc
        except CBError as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            await self._audit_event(
                principal=principal,
                tool_name=tool.name,
                outcome="error",
                args_summary=validated_args.model_dump(mode="json"),
                latency_ms=latency_ms,
                error_code=exc.code,
                request_id=request_id,
            )
            raise
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            logger.error(
                "tool_gateway.execution_failed",
                tool_name=tool.name,
                error=type(exc).__name__,
            )
            await self._audit_event(
                principal=principal,
                tool_name=tool.name,
                outcome="error",
                args_summary=validated_args.model_dump(mode="json"),
                latency_ms=latency_ms,
                error_code="mcp_error",
                request_id=request_id,
            )
            raise MCPError(f"Tool '{tool.name}' failed: {type(exc).__name__}") from exc

        # 7. Validate & sanitize output
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        sanitized_data = sanitize_tool_output(raw_output)
        untrusted_text = wrap_untrusted_output(tool.name, sanitized_data)

        # 8. Audit log
        await self._audit_event(
            principal=principal,
            tool_name=tool.name,
            outcome="allowed",
            args_summary=validated_args.model_dump(mode="json"),
            latency_ms=latency_ms,
            request_id=request_id,
        )

        return ToolResult(
            tool_name=tool.name,
            ok=True,
            data=sanitized_data,
            untrusted_text=untrusted_text,
            metadata={"latency_ms": latency_ms, "tool_name": tool.name},
        )
