"""Async HTTP + SSE client for communicating with the CB-Assist FastAPI service.

Why: isolates network I/O, SSE line parsing, and friendly HTTP error translation
(401/403/429 with `retry_after`/503) from Streamlit widgets so the UI stays clean
and the client is 100% testable offline via `httpx.ASGITransport`.

Task: T12  (see docs/todo/T12-*.md)
"""

from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class SSEEvent:
    """Single parsed Server-Sent Event frame."""

    event: str
    data: dict[str, Any]


class APIError(Exception):
    """Typed HTTP/API error with user-friendly message and optional `retry_after`."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str = "api_error",
        retry_after: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.user_message = message
        self.retry_after = retry_after
        super().__init__(message)


class SSELineParser:
    """Incremental line-by-line SSE parser that ignores heartbeat comments (`:...`)."""

    def __init__(self) -> None:
        self._event = "message"
        self._data_lines: list[str] = []

    def feed(self, line: str) -> SSEEvent | None:
        """Feed one decoded line; return an `SSEEvent` when a frame completes."""
        stripped = line.rstrip("\r\n")
        if stripped.startswith(":"):
            return None
        if not stripped:
            return self.flush()
        if stripped.startswith("event:"):
            self._event = stripped.split(":", 1)[1].strip() or "message"
            return None
        if stripped.startswith("data:"):
            self._data_lines.append(stripped.split(":", 1)[1].lstrip())
            return None
        return None

    def flush(self) -> SSEEvent | None:
        """Flush any buffered frame at end-of-stream."""
        if not self._data_lines:
            self._event = "message"
            return None
        raw = "\n".join(self._data_lines)
        event_name = self._event
        self._event = "message"
        self._data_lines = []
        try:
            parsed = json.loads(raw)
            payload = parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            payload = {"text": raw}
        return SSEEvent(event=event_name, data=payload)


def parse_sse_lines(lines: Iterable[str]) -> list[SSEEvent]:
    """Parse an iterable of SSE lines into a list of `SSEEvent` objects."""
    parser = SSELineParser()
    events: list[SSEEvent] = []
    for line in lines:
        evt = parser.feed(line)
        if evt is not None:
            events.append(evt)
    tail = parser.flush()
    if tail is not None:
        events.append(tail)
    return events


def _parse_retry_after(response: httpx.Response, body: dict[str, Any]) -> float | None:
    detail = body.get("detail")
    if isinstance(detail, dict) and detail.get("retry_after") is not None:
        try:
            return float(detail["retry_after"])
        except (TypeError, ValueError):
            pass
    header = response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    return None


def _build_api_error(response: httpx.Response, raw_body: bytes | None = None) -> APIError:
    body: dict[str, Any] = {}
    try:
        parsed = json.loads(raw_body.decode("utf-8")) if raw_body is not None else response.json()
        if isinstance(parsed, dict):
            body = parsed
    except Exception:
        body = {}

    status_code = response.status_code
    retry_after = _parse_retry_after(response, body)
    detail = body.get("detail")
    server_code = (
        str(detail.get("code"))
        if isinstance(detail, dict) and detail.get("code")
        else str(body.get("code") or f"http_{status_code}")
    )

    if status_code == 401:
        msg = "Session expired or invalid credentials. Please sign in again."
    elif status_code == 403:
        msg = "Access denied: your role does not have permission for this action."
    elif status_code == 429:
        wait = max(1, math.ceil(retry_after)) if retry_after is not None else 5
        msg = f"Rate limit reached. Please wait {wait}s before sending another request."
    elif status_code in (503, 504):
        msg = "The assistant service is temporarily unavailable. Please try again shortly."
    else:
        server_msg = (
            str(detail.get("message"))
            if isinstance(detail, dict) and detail.get("message")
            else str(body.get("message") or f"Request failed with status {status_code}.")
        )
        msg = server_msg

    return APIError(status_code, msg, code=server_code, retry_after=retry_after)


class CBAssistClient:
    """Async HTTP + SSE client wrapping the CB-Assist FastAPI endpoints."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._timeout = timeout

    def _make_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            transport=self._transport,
            timeout=self._timeout,
        )

    @staticmethod
    def _auth_headers(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    async def login(self, username: str, password: str) -> dict[str, Any]:
        """Authenticate against `POST /auth/login` and return token + user info."""
        async with self._make_client() as client:
            resp = await client.post(
                "/auth/login",
                json={"username": username, "password": password},
            )
            if resp.status_code >= 400:
                raise _build_api_error(resp)
            return dict(resp.json())

    async def me(self, token: str) -> dict[str, Any]:
        """Fetch authenticated identity from `GET /auth/me`."""
        async with self._make_client() as client:
            resp = await client.get("/auth/me", headers=self._auth_headers(token))
            if resp.status_code >= 400:
                raise _build_api_error(resp)
            return dict(resp.json())

    async def stream_chat(
        self,
        token: str,
        message: str,
        *,
        thread_id: str | None = None,
    ) -> AsyncIterator[SSEEvent]:
        """Stream SSE events from `POST /chat/stream` using `httpx.AsyncClient.stream`."""
        payload: dict[str, Any] = {"message": message}
        if thread_id:
            payload["thread_id"] = thread_id

        parser = SSELineParser()
        async with self._make_client() as client:
            async with client.stream(
                "POST",
                "/chat/stream",
                json=payload,
                headers={
                    **self._auth_headers(token),
                    "Accept": "text/event-stream",
                },
            ) as response:
                if response.status_code >= 400:
                    raw = await response.aread()
                    raise _build_api_error(response, raw)

                async for line in response.aiter_lines():
                    evt = parser.feed(line)
                    if evt is not None:
                        yield evt
                tail = parser.flush()
                if tail is not None:
                    yield tail

    async def approve(
        self,
        token: str,
        *,
        thread_id: str,
        approve: bool,
        comment: str = "",
    ) -> dict[str, Any]:
        """Submit Admin HITL decision to `POST /chat/approve`."""
        async with self._make_client() as client:
            resp = await client.post(
                "/chat/approve",
                json={"thread_id": thread_id, "approve": approve, "comment": comment},
                headers=self._auth_headers(token),
            )
            if resp.status_code >= 400:
                raise _build_api_error(resp)
            return dict(resp.json())

    async def submit_feedback(
        self,
        token: str,
        *,
        thread_id: str,
        message_id: str,
        rating: str,
        comment: str = "",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Submit thumbs-up/down feedback to `POST /feedback`."""
        payload: dict[str, Any] = {
            "thread_id": thread_id,
            "message_id": message_id,
            "rating": rating,
            "comment": comment,
        }
        if run_id:
            payload["run_id"] = run_id

        async with self._make_client() as client:
            resp = await client.post(
                "/feedback",
                json=payload,
                headers=self._auth_headers(token),
            )
            if resp.status_code >= 400:
                raise _build_api_error(resp)
            return dict(resp.json())

    async def health(self) -> dict[str, Any]:
        """Check API readiness via `GET /ready`."""
        async with self._make_client() as client:
            resp = await client.get("/ready")
            if resp.status_code >= 400:
                raise _build_api_error(resp)
            return dict(resp.json())
