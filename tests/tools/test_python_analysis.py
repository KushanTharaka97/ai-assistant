"""Unit tests for PythonAnalysisTool AST sandbox, computations, and CPU timeout."""

from __future__ import annotations

import pytest

from cb_assistant.domain import Department, Principal, Role
from cb_assistant.errors import AuthzError, GuardrailViolation, ToolTimeoutError
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.python_analysis import PythonAnalysisTool, validate_python_ast
from cb_assistant.tools.registry import ToolRegistry

_ANALYST = Principal(user_id="u-analyst", role=Role.ANALYST, department=Department.PAYMENTS)
_VIEWER = Principal(user_id="u-viewer", role=Role.VIEWER, department=Department.PAYMENTS)


async def test_python_analysis_pandas_and_statistics_aggregation() -> None:
    gateway = ToolGateway(ToolRegistry([PythonAnalysisTool()]))
    rows = [
        {"service": "payment-orchestrator", "duration_min": 95, "failed_transactions": 28500},
        {"service": "payment-orchestrator", "duration_min": 65, "failed_transactions": 19400},
        {"service": "card-authorization", "duration_min": 45, "failed_transactions": 41000},
    ]
    code = """
import math
import statistics
grouped = df.groupby("service")["duration_min"].mean().to_dict()
result = {
    "mean_by_service": grouped,
    "median_duration": statistics.median([r["duration_min"] for r in rows]),
    "total_failed": int(df["failed_transactions"].sum()),
    "sqrt_count": round(math.sqrt(len(rows)), 3),
}
"""
    res = await gateway.execute(_ANALYST, "python_analysis", {"code": code, "rows": rows})

    assert res.ok is True
    assert res.data["row_count"] == 3
    assert res.data["result"]["mean_by_service"]["payment-orchestrator"] == 80.0
    assert res.data["result"]["median_duration"] == 65
    assert res.data["result"]["total_failed"] == 88900


async def test_python_analysis_denied_for_viewer() -> None:
    gateway = ToolGateway(ToolRegistry([PythonAnalysisTool()]))
    with pytest.raises(AuthzError):
        await gateway.execute(_VIEWER, "python_analysis", {"code": "result = 1 + 1"})


@pytest.mark.parametrize(
    "escape_code",
    [
        "import os\nresult = os.listdir('.')",
        "from subprocess import run\nresult = run(['id'])",
        "result = open('/etc/passwd').read()",
        "result = eval('1 + 1')",
        "exec('x = 1')",
        "result = __import__('os').getcwd()",
        "result = ().__class__.__bases__[0].__subclasses__()",
        "result = getattr(df, '__class__')",
        "from pandas import *\nresult = 1",
        "def __sneaky():\n    return 1\nresult = __sneaky()",
    ],
)
def test_python_analysis_blocks_sandbox_escapes(escape_code: str) -> None:
    with pytest.raises(GuardrailViolation):
        validate_python_ast(escape_code)


async def test_python_analysis_enforces_cpu_and_wall_timeout() -> None:
    tool = PythonAnalysisTool(cpu_limit_seconds=1, wall_timeout_seconds=1.5)
    gateway = ToolGateway(ToolRegistry([tool]), default_timeout_seconds=5.0)

    with pytest.raises(ToolTimeoutError):
        await gateway.execute(
            _ANALYST,
            "python_analysis",
            {"code": "x = 0\nwhile True:\n    x += 1\nresult = x"},
        )
