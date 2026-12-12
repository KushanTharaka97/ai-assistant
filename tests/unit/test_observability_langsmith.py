"""Offline unit tests for T13 LangSmith observability, PII redaction, and feedback."""

from __future__ import annotations

import os
from datetime import date
from typing import Any

import pytest
from pydantic import SecretStr

from cb_assistant.config import Settings
from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal, Role
from cb_assistant.observability.langsmith import (
    build_trace_config,
    configure_langsmith,
    format_retriever_outputs,
    is_langsmith_enabled,
    record_langsmith_feedback,
    redact_trace_payload,
)
from cb_assistant.retrieval.models import RetrievedChunk, ScoreBreakdown
from cb_assistant.security.input_guard import InputGuard


def _make_settings(*, tracing: bool = True, api_key: str = "") -> Settings:
    return Settings(
        google_api_key=SecretStr("test-google-key"),
        pinecone_api_key=SecretStr("test-pinecone-key"),
        jwt_secret=SecretStr("test-jwt-secret-key-at-least-32-bytes-long"),
        langsmith_tracing=tracing,
        langsmith_api_key=SecretStr(api_key),
        langsmith_project="cb-ai-assistant",
        app_env="test",
    )


def test_configure_langsmith_enabled_and_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    disabled_cfg = _make_settings(tracing=True, api_key="")
    assert is_langsmith_enabled(disabled_cfg) is False
    assert configure_langsmith(disabled_cfg) is False
    assert os.environ["LANGSMITH_TRACING"] == "false"

    enabled_cfg = _make_settings(tracing=True, api_key="lsv2_test_key_value_123456")
    assert is_langsmith_enabled(enabled_cfg) is True
    assert configure_langsmith(enabled_cfg) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "cb-ai-assistant"

    # Reset env to disabled so subsequent tests stay offline
    configure_langsmith(disabled_cfg)


def test_build_trace_config_includes_thread_id_and_metadata() -> None:
    principal = Principal(user_id="ana", role=Role.ANALYST, department=Department.PAYMENTS)
    cfg = _make_settings(tracing=False)
    trace_cfg = build_trace_config(
        "thread-99",
        principal,
        request_id="req-1",
        route="research",
        guardrail_outcome="allow",
        settings=cfg,
    )
    assert trace_cfg["configurable"] == {"thread_id": "thread-99"}
    assert trace_cfg["metadata"]["thread_id"] == "thread-99"
    assert trace_cfg["metadata"]["user_id"] == "ana"
    assert trace_cfg["metadata"]["role"] == "analyst"
    assert trace_cfg["metadata"]["route"] == "research"
    assert trace_cfg["metadata"]["guardrail_outcome"] == "allow"
    assert trace_cfg["metadata"]["app_env"] == "test"
    assert "analyst" in trace_cfg["tags"]
    assert "route:research" in trace_cfg["tags"]


def test_redact_trace_payload_and_format_retriever_outputs() -> None:
    raw = {
        "query": "Check NIC 199012345678 and email a@bank.lk",
        "api_key": "lsv2_secret_value_should_hide",
        "nested": [{"note": "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1In0.sig1234567890"}],
    }
    redacted = redact_trace_payload(raw)
    assert "199012345678" not in redacted["query"]
    assert "a@bank.lk" not in redacted["query"]
    assert redacted["api_key"] == "[REDACTED]"
    assert "eyJhbGci" not in redacted["nested"][0]["note"]

    chunk = RetrievedChunk(
        chunk_id="POL-001#0",
        doc_id="POL-001",
        title="Policy",
        section="SLA",
        department=Department.CARDS,
        document_type=DocumentType.POLICY,
        access_level=AccessLevel.INTERNAL,
        created_date=date(2026, 6, 1),
        created_ts=1780272000,
        text="Contact support@bank.lk for escalation.",
        scores=ScoreBreakdown(hybrid=0.9),
    )
    formatted = format_retriever_outputs([chunk])
    assert len(formatted["documents"]) == 1
    assert "support@bank.lk" not in formatted["documents"][0]["page_content"]
    assert formatted["documents"][0]["metadata"]["doc_id"] == "POL-001"


class _FakeLangSmithClient:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self._should_fail = should_fail

    def create_feedback(self, run_id: str, key: str = "unnamed", **kwargs: Any) -> dict[str, Any]:
        if self._should_fail:
            raise RuntimeError("langsmith unreachable")
        self.calls.append({"run_id": run_id, "key": key, **kwargs})
        return {"ok": True}


async def test_record_langsmith_feedback_and_graceful_degradation() -> None:
    fake_client = _FakeLangSmithClient()

    # No-op when run_id is None
    assert await record_langsmith_feedback(None, rating="up", client=fake_client) is False
    assert fake_client.calls == []

    # Attaches score=1.0 and redacts PII in comment
    ok = await record_langsmith_feedback(
        "run-123",
        rating="up",
        comment="Great answer, reach me at bob@bank.lk",
        user_id="bob",
        client=fake_client,
    )
    assert ok is True
    assert fake_client.calls[0]["run_id"] == "run-123"
    assert fake_client.calls[0]["key"] == "user_score"
    assert fake_client.calls[0]["score"] == 1.0
    assert "bob@bank.lk" not in fake_client.calls[0]["comment"]

    # Degrades gracefully when LangSmith raises (never throws to caller)
    broken_client = _FakeLangSmithClient(should_fail=True)
    assert await record_langsmith_feedback("run-999", rating="down", client=broken_client) is False


async def test_traceable_input_guard_runs_offline() -> None:
    guard = InputGuard()
    res = await guard.inspect("What is the card SLA? Email a@bank.lk")
    assert res.blocked is False
    assert "[REDACTED:EMAIL]" in res.sanitized_text
