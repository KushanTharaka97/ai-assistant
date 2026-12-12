"""Token bucket rate-limiter tests (burst, refill, per-user isolation, role limits).

Task: T03  (see docs/todo/T03-*.md)
"""

from __future__ import annotations

import asyncio
import secrets

import pytest
from pydantic import SecretStr

from cb_assistant.config import RateLimitConfig, Settings
from cb_assistant.domain import Department, Principal, Role
from cb_assistant.errors import RateLimited
from cb_assistant.security.rate_limiter import TokenBucketRateLimiter


class FakeClock:
    """Deterministic monotonic clock for testing token bucket refills."""

    def __init__(self, start: float = 1000.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def _principal(user_id: str, role: Role) -> Principal:
    return Principal(user_id=user_id, role=role, department=Department.PAYMENTS)


def _test_settings() -> Settings:
    return Settings(
        google_api_key=SecretStr("test-google-key"),
        pinecone_api_key=SecretStr("test-pinecone-key"),
        jwt_secret=SecretStr(secrets.token_hex(32)),
        rate_limit_viewer=RateLimitConfig(capacity=2, refill_per_sec=0.5),
        rate_limit_analyst=RateLimitConfig(capacity=4, refill_per_sec=1.0),
        rate_limit_admin=RateLimitConfig(capacity=6, refill_per_sec=2.0),
    )


async def test_burst_allowed_then_blocked_with_retry_after() -> None:
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(settings=_test_settings(), clock=clock)
    viewer = _principal("nimali.viewer", Role.VIEWER)

    first = await limiter.check(viewer)
    second = await limiter.check(viewer)
    blocked = await limiter.check(viewer)

    assert first.allowed is True
    assert first.remaining == pytest.approx(1.0)
    assert second.allowed is True
    assert second.remaining == pytest.approx(0.0)

    assert blocked.allowed is False
    assert blocked.retry_after == pytest.approx(2.0)
    assert blocked.event is not None
    assert blocked.event.type == "rate_limit"
    assert blocked.event.code == "rate_limited"
    assert blocked.event.user_id == viewer.user_id
    assert blocked.event.role is Role.VIEWER
    assert blocked.event.retry_after == pytest.approx(2.0)


async def test_refill_after_wait_restores_tokens() -> None:
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(settings=_test_settings(), clock=clock)
    viewer = _principal("nimali.viewer", Role.VIEWER)

    # Exhaust capacity=2 (refill=0.5 tokens/sec -> 1 token every 2s).
    assert (await limiter.check(viewer)).allowed is True
    assert (await limiter.check(viewer)).allowed is True
    assert (await limiter.check(viewer)).allowed is False

    # Partial refill (1s -> 0.5 tokens) is still insufficient for cost=1.
    clock.advance(1.0)
    still_blocked = await limiter.check(viewer)
    assert still_blocked.allowed is False
    assert still_blocked.retry_after == pytest.approx(1.0)

    # Another 1s -> 1.0 token available, request succeeds.
    clock.advance(1.0)
    recovered = await limiter.check(viewer)
    assert recovered.allowed is True
    assert recovered.retry_after == 0.0

    # Long idle caps tokens at capacity (cannot overfill past 2).
    clock.advance(100.0)
    after_idle = await limiter.check(viewer)
    assert after_idle.allowed is True
    assert after_idle.remaining == pytest.approx(1.0)


async def test_user_isolation() -> None:
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(settings=_test_settings(), clock=clock)
    viewer_a = _principal("viewer.a", Role.VIEWER)
    viewer_b = _principal("viewer.b", Role.VIEWER)

    # Exhaust viewer_a's bucket.
    assert (await limiter.check(viewer_a)).allowed is True
    assert (await limiter.check(viewer_a)).allowed is True
    assert (await limiter.check(viewer_a)).allowed is False

    # viewer_b still has full capacity.
    b_decision = await limiter.check(viewer_b)
    assert b_decision.allowed is True
    assert b_decision.remaining == pytest.approx(1.0)


async def test_role_specific_limits_from_settings() -> None:
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(settings=_test_settings(), clock=clock)

    viewer = _principal("u.viewer", Role.VIEWER)
    analyst = _principal("u.analyst", Role.ANALYST)
    admin = _principal("u.admin", Role.ADMIN)

    for _ in range(2):
        assert (await limiter.check(viewer)).allowed is True
    assert (await limiter.check(viewer)).allowed is False

    for _ in range(4):
        assert (await limiter.check(analyst)).allowed is True
    assert (await limiter.check(analyst)).allowed is False

    for _ in range(6):
        assert (await limiter.check(admin)).allowed is True
    assert (await limiter.check(admin)).allowed is False


async def test_consume_or_raise_raises_rate_limited() -> None:
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(settings=_test_settings(), clock=clock)
    viewer = _principal("u.viewer", Role.VIEWER)

    await limiter.consume_or_raise(viewer)
    await limiter.consume_or_raise(viewer)

    with pytest.raises(RateLimited) as exc_info:
        await limiter.consume_or_raise(viewer)

    assert exc_info.value.code == "rate_limited"
    assert exc_info.value.retry_after == pytest.approx(2.0)


async def test_concurrent_calls_respect_capacity() -> None:
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(settings=_test_settings(), clock=clock)
    analyst = _principal("u.analyst", Role.ANALYST)

    decisions = await asyncio.gather(*(limiter.check(analyst) for _ in range(10)))
    allowed_count = sum(1 for d in decisions if d.allowed)
    blocked_count = sum(1 for d in decisions if not d.allowed)

    assert allowed_count == 4
    assert blocked_count == 6
