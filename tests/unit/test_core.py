"""Unit tests for T01 core modules: config, domain, errors, logging, Gemini factory.

Task: T01  (see docs/todo/T01-*.md)
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr, ValidationError

from cb_assistant.config import RateLimitConfig, Settings, get_settings, parse_rate_limit
from cb_assistant.domain import (
    AccessLevel,
    Citation,
    Department,
    DocumentType,
    Principal,
    Role,
)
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
from cb_assistant.llm.gemini import ainvoke_chat, get_chat_model
from cb_assistant.logging import (
    bind_log_context,
    clear_log_context,
    configure_logging,
    get_logger,
    redact_sensitive_data,
)


def _base_env() -> dict[str, str]:
    """Minimal valid env vars for Settings without touching any real `.env`."""
    return {
        "GOOGLE_API_KEY": "fake-google-key",
        "GEMINI_FAST_MODEL": "gemini-2.5-flash",
        "GEMINI_PRO_MODEL": "gemini-2.5-pro",
        "GEMINI_EMBEDDING_MODEL": "gemini-embedding-001",
        "EMBEDDING_DIM": "768",
        "PINECONE_API_KEY": "fake-pinecone-key",
        "PINECONE_INDEX": "cb-knowledge",
        "PINECONE_CLOUD": "aws",
        "PINECONE_REGION": "us-east-1",
        "HYBRID_ALPHA": "0.6",
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "fake-langsmith-key",
        "LANGSMITH_PROJECT": "cb-ai-assistant",
        "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
        "APP_ENV": "test",
        "JWT_SECRET": "fake-jwt-secret",
        "JWT_TTL_MINUTES": "60",
        "ASSUMED_TODAY": "2026-12-12",
        "API_BASE_URL": "http://localhost:8000",
        "MCP_SERVER_URL": "http://localhost:8001/mcp",
        "CHECKPOINT_DB": "./.data/checkpoints.sqlite",
        "MEMORY_DB": "./.data/memory.sqlite",
        "RATE_LIMIT_VIEWER": "10,0.2",
        "RATE_LIMIT_ANALYST": "20,0.5",
        "RATE_LIMIT_ADMIN": "40,1.0",
        "RLM_MAX_DEPTH": "2",
        "RLM_MAX_SUBAGENT_CALLS": "12",
        "RLM_BATCH_SIZE": "4",
        "RLM_TIMEOUT_SECONDS": "90",
        "TOOL_TIMEOUT_SECONDS": "15",
    }


def _make_settings(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, str] | None = None,
) -> Settings:
    env = _base_env()
    if overrides:
        env.update(overrides)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return Settings(_env_file=None)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Settings & rate limit parsing
# ---------------------------------------------------------------------------


def test_settings_parses_all_env_vars_and_rate_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_settings(monkeypatch, {"RATE_LIMIT_VIEWER": "15, 0.25", "HYBRID_ALPHA": "0.75"})

    assert cfg.google_api_key.get_secret_value() == "fake-google-key"
    assert "fake-google-key" not in repr(cfg)
    assert cfg.embedding_dim == 768
    assert cfg.hybrid_alpha == 0.75
    assert cfg.assumed_today == date(2026, 12, 12)
    assert cfg.checkpoint_db == Path("./.data/checkpoints.sqlite")
    assert cfg.rate_limit_viewer == RateLimitConfig(capacity=15, refill_per_sec=0.25)
    assert cfg.rate_limit_analyst == RateLimitConfig(capacity=20, refill_per_sec=0.5)
    assert cfg.rate_limit_admin == RateLimitConfig(capacity=40, refill_per_sec=1.0)
    assert cfg.rlm_max_depth == 2
    assert cfg.tool_timeout_seconds == 15.0


@pytest.mark.parametrize("bad_value", ["10", "10,0.2,3", "abc,0.5", "0,0.5", "10,-1.0", ""])
def test_parse_rate_limit_rejects_invalid_strings(bad_value: str) -> None:
    with pytest.raises(ValueError):
        parse_rate_limit(bad_value)


def test_settings_rejects_invalid_hybrid_alpha(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        _make_settings(monkeypatch, {"HYBRID_ALPHA": "1.5"})


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in _base_env().items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    try:
        first = get_settings()
        second = get_settings()
        assert first is second
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Domain models & AccessLevel ordering
# ---------------------------------------------------------------------------


def test_access_level_ordering_is_sensitivity_not_alphabetical() -> None:
    ordered = [
        AccessLevel.PUBLIC,
        AccessLevel.INTERNAL,
        AccessLevel.CONFIDENTIAL,
        AccessLevel.RESTRICTED,
    ]
    for i, lower in enumerate(ordered):
        for j, higher in enumerate(ordered):
            assert (lower < higher) == (i < j)
            assert (lower <= higher) == (i <= j)
            assert (lower > higher) == (i > j)
            assert (lower >= higher) == (i >= j)

    # Explicitly verify against alphabetical trap: "confidential" < "internal" as str
    assert "confidential" < "internal"
    assert AccessLevel.INTERNAL < AccessLevel.CONFIDENTIAL
    assert AccessLevel.up_to(AccessLevel.INTERNAL) == [
        AccessLevel.PUBLIC,
        AccessLevel.INTERNAL,
    ]


def test_principal_and_citation_models() -> None:
    principal = Principal(user_id="u-1", role=Role.ANALYST, department=Department.PAYMENTS)
    assert principal.role == Role.ANALYST
    assert principal.department == Department.PAYMENTS

    citation = Citation(
        doc_id="INC-2026-044",
        title="Card payment decline spike",
        section="Root Cause",
        score=0.91,
    )
    assert citation.doc_id == "INC-2026-044"
    assert len(list(DocumentType)) == 6


# ---------------------------------------------------------------------------
# Error hierarchy
# ---------------------------------------------------------------------------


def test_error_hierarchy_and_safe_messages() -> None:
    err_classes: list[type[CBError]] = [
        LLMError,
        VectorDBError,
        MCPError,
        ToolTimeoutError,
        AuthzError,
        GuardrailViolation,
        InvalidRequest,
    ]
    for cls in err_classes:
        err = cls("internal detail")
        assert isinstance(err, CBError)
        assert err.code
        assert err.user_message
        assert "internal detail" not in err.user_message

    rl = RateLimited(retry_after=4.5)
    assert isinstance(rl, CBError)
    assert rl.retry_after == 4.5
    assert rl.retryable is True
    assert rl.code == "rate_limited"
    assert isinstance(ToolTimeoutError(), MCPError)


# ---------------------------------------------------------------------------
# Structured logging & PII/secret redaction
# ---------------------------------------------------------------------------


def test_redact_sensitive_data_masks_secrets_and_pii() -> None:
    event: dict[str, Any] = {
        "event": "user query",
        "api_key": "should-hide",
        "jwt_token": "eyJhbGciOiJIUzI1NiJ9.abc.def",
        "secret_obj": SecretStr("top-secret"),
        "note": (
            "Card 4532-1234-5678-9012, NIC 912345678V and 199512345678, "
            "account 100234567890, key AIzaSyD1234567890abcdef12345"
        ),
    }
    redacted = redact_sensitive_data(None, "info", event)
    expected_mask = "[REDACTED]"
    assert redacted["api_key"] == expected_mask
    assert redacted["jwt_token"] == expected_mask
    assert redacted["secret_obj"] == expected_mask
    note = str(redacted["note"])
    assert "4532-1234-5678-9012" not in note
    assert "912345678V" not in note
    assert "199512345678" not in note
    assert "100234567890" not in note
    assert "AIzaSyD1234567890abcdef12345" not in note
    assert "[REDACTED_CARD]" in note
    assert "[REDACTED_NIC]" in note
    assert "[REDACTED_ACCOUNT]" in note
    assert "[REDACTED_KEY]" in note


def test_configure_logging_emits_json_with_context_vars(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    clear_log_context()
    bind_log_context(request_id="req-123", user_id="u-42", thread_id="thr-9")
    try:
        get_logger("test").info("hello", authorization="Bearer secret-token-value")
    finally:
        clear_log_context()

    out = capsys.readouterr().out.strip().splitlines()[-1]
    parsed = json.loads(out)
    assert parsed["event"] == "hello"
    assert parsed["request_id"] == "req-123"
    assert parsed["user_id"] == "u-42"
    assert parsed["thread_id"] == "thr-9"
    assert parsed["authorization"] == "[REDACTED]"


# ---------------------------------------------------------------------------
# Gemini factory & LLMError handling
# ---------------------------------------------------------------------------


def test_get_chat_model_constructs_fast_and_pro_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_settings(monkeypatch)
    fast = get_chat_model("fast", settings=cfg)
    pro = get_chat_model("pro", settings=cfg)

    assert hasattr(fast, "ainvoke")
    assert hasattr(pro, "ainvoke")
    fallbacks = getattr(pro, "fallbacks", None)
    assert fallbacks is not None
    assert len(fallbacks) == 1

    with pytest.raises(ValueError):
        get_chat_model("unknown", settings=cfg)  # type: ignore[arg-type]


async def test_ainvoke_chat_raises_llm_error_with_safe_message_on_failure() -> None:
    def _boom(_x: Any) -> AIMessage:
        raise RuntimeError("upstream 503 with secret-header")

    failing_model = RunnableLambda(_boom)
    with pytest.raises(LLMError) as exc_info:
        await ainvoke_chat(failing_model, "ping")

    err = exc_info.value
    assert err.code == "llm_error"
    assert err.retryable is True
    assert "secret-header" not in err.user_message
    assert "503" not in err.user_message


async def test_ainvoke_chat_falls_back_and_handles_timeout() -> None:
    def _boom(_x: Any) -> AIMessage:
        raise RuntimeError("pro failed")

    def _ok(_x: Any) -> AIMessage:
        return AIMessage(content="fallback ok")

    pro_with_fallback = RunnableLambda(_boom).with_fallbacks([RunnableLambda(_ok)])
    reply = await ainvoke_chat(pro_with_fallback, "hello")
    assert reply.content == "fallback ok"

    async def _slow(_x: Any) -> AIMessage:
        await asyncio.sleep(5)
        return AIMessage(content="late")

    with pytest.raises(LLMError) as exc_info:
        await ainvoke_chat(RunnableLambda(_slow), "hello", timeout_seconds=0.02)
    assert "timed out" in str(exc_info.value).lower()
    assert "too long" in exc_info.value.user_message.lower()
