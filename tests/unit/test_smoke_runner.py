"""Unit tests for the smoke-test runner; no real network or SDK calls are made."""

from __future__ import annotations

import pytest
from scripts import smoke_test


async def _ok() -> str:
    return "fine"


async def _boom() -> str:
    raise ValueError("bad key")


async def test_run_check_reports_success() -> None:
    result = await smoke_test.run_check("a", _ok)
    assert result == smoke_test.CheckResult("a", True, "fine")


async def test_run_check_converts_exception_to_failure() -> None:
    result = await smoke_test.run_check("b", _boom)
    assert not result.ok
    assert result.detail == "ValueError: bad key"


async def test_run_check_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    async def slow() -> str:
        await asyncio.sleep(1)
        return "late"

    monkeypatch.setattr(smoke_test, "CHECK_TIMEOUT_SECONDS", 0.01)
    result = await smoke_test.run_check("c", slow)
    assert not result.ok
    assert result.detail.startswith("TimeoutError")


def test_main_exit_code_zero_when_all_pass(capsys: pytest.CaptureFixture[str]) -> None:
    assert smoke_test.main([("a", _ok), ("b", _ok)]) == 0
    assert "2/2 checks passed" in capsys.readouterr().out


def test_main_exit_code_one_when_any_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert smoke_test.main([("a", _ok), ("b", _boom)]) == 1
    out = capsys.readouterr().out
    assert "1/2 checks passed" in out
    assert "bad key" in out


def test_require_names_variable_but_never_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY is not set"):
        smoke_test._require("GOOGLE_API_KEY")
