"""Request-ID, structured access-logging middleware, and global `CBError` exception handlers.

Why: guarantees every HTTP request carries a correlation `X-Request-ID`, emits a
structured access log without leaking secrets/PII, and translates domain `CBError`
subclasses (and unexpected failures) into safe HTTP status codes and JSON payloads.

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from cb_assistant.api.schemas import ErrorResponse
from cb_assistant.errors import (
    AuthzError,
    CBError,
    GuardrailViolation,
    InvalidRequest,
    LLMError,
    MCPError,
    RateLimited,
    ToolTimeoutError,
    VectorDBError,
)
from cb_assistant.logging import bind_log_context, clear_log_context, get_logger

_logger = get_logger(__name__)


def _status_for_cb_error(exc: CBError) -> int:
    if isinstance(exc, (InvalidRequest, GuardrailViolation)):
        return status.HTTP_400_BAD_REQUEST
    if isinstance(exc, AuthzError):
        return status.HTTP_403_FORBIDDEN
    if isinstance(exc, RateLimited):
        return status.HTTP_429_TOO_MANY_REQUESTS
    if isinstance(exc, ToolTimeoutError):
        return status.HTTP_504_GATEWAY_TIMEOUT
    if isinstance(exc, (LLMError, VectorDBError, MCPError)):
        return status.HTTP_503_SERVICE_UNAVAILABLE
    return status.HTTP_500_INTERNAL_SERVER_ERROR


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assign `X-Request-ID`, bind structlog contextvars, and emit structured access logs."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        bind_log_context(request_id=request_id)
        started = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            _logger.error(
                "api.request_failed",
                method=request.method,
                path=request.url.path,
                latency_ms=latency_ms,
                error_type=type(exc).__name__,
            )
            raise
        else:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            response.headers["X-Request-ID"] = request_id
            _logger.info(
                "api.request",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                latency_ms=latency_ms,
            )
            return response
        finally:
            clear_log_context()


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global `CBError` and fallback `Exception` handlers to `app`."""

    @app.exception_handler(CBError)
    async def _handle_cb_error(request: Request, exc: CBError) -> JSONResponse:
        http_status = _status_for_cb_error(exc)
        request_id = getattr(request.state, "request_id", None)
        headers: dict[str, str] = {}
        if isinstance(exc, RateLimited):
            headers["Retry-After"] = str(max(1, math.ceil(exc.retry_after)))
        if request_id:
            headers["X-Request-ID"] = str(request_id)

        payload = ErrorResponse(
            code=exc.code,
            message=exc.user_message,
            request_id=str(request_id) if request_id else None,
        )
        _logger.warning(
            "api.cb_error",
            code=exc.code,
            status_code=http_status,
            path=request.url.path,
        )
        return JSONResponse(
            status_code=http_status,
            content=payload.model_dump(),
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        headers = {"X-Request-ID": str(request_id)} if request_id else {}
        payload = ErrorResponse(
            code="internal_error",
            message="An unexpected error occurred while processing your request.",
            request_id=str(request_id) if request_id else None,
        )
        _logger.error(
            "api.unhandled_exception",
            error_type=type(exc).__name__,
            path=request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
            headers=headers,
        )
