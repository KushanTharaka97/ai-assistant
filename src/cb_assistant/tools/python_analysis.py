"""Python Analysis Tool: sandboxed pandas-style aggregation over retrieved/structured data.

Why: lets analyst+ users compute aggregations, statistics, and trends over tabular rows
returned by earlier tools without exposing arbitrary code execution, filesystem access,
network access, or runaway CPU consumption.

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import sys
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.auth.rbac import Permission
from cb_assistant.domain import Principal
from cb_assistant.errors import GuardrailViolation, InvalidRequest, MCPError, ToolTimeoutError
from cb_assistant.tools.base import BaseTool, ToolRisk

ALLOWED_MODULES: frozenset[str] = frozenset({"pandas", "statistics", "math", "json"})

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "type",
        "object",
        "super",
        "memoryview",
        "help",
        "exit",
        "quit",
        "os",
        "sys",
        "subprocess",
        "socket",
        "pathlib",
        "shutil",
        "importlib",
        "builtins",
        "ctypes",
        "pickle",
    }
)

DEFAULT_CPU_LIMIT_SECONDS = 5
DEFAULT_WALL_TIMEOUT_SECONDS = 12.0


def validate_python_ast(code: str) -> None:
    """Validate that `code` obeys the AST sandbox policy; raise `GuardrailViolation` if not."""
    if not code.strip():
        raise InvalidRequest("Python analysis code must not be empty.")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise InvalidRequest(f"Invalid Python syntax: {exc.msg} (line {exc.lineno})") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_MODULES:
                    raise GuardrailViolation(
                        f"Disallowed import '{alias.name}'. Allowed modules: "
                        f"{sorted(ALLOWED_MODULES)}."
                    )
                if alias.asname and "__" in alias.asname:
                    raise GuardrailViolation("Dunder import aliases are not allowed.")

        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                raise GuardrailViolation("Relative imports are not allowed.")
            root = node.module.split(".", 1)[0]
            if root not in ALLOWED_MODULES:
                raise GuardrailViolation(
                    f"Disallowed import from '{node.module}'. Allowed modules: "
                    f"{sorted(ALLOWED_MODULES)}."
                )
            for alias in node.names:
                if alias.name == "*" or "__" in alias.name:
                    raise GuardrailViolation(
                        f"Disallowed imported symbol '{alias.name}' from '{node.module}'."
                    )
                if alias.asname and "__" in alias.asname:
                    raise GuardrailViolation("Dunder import aliases are not allowed.")

        elif isinstance(node, ast.Attribute):
            if "__" in node.attr or node.attr.startswith("_"):
                raise GuardrailViolation(
                    f"Access to private/dunder attribute '{node.attr}' is not allowed."
                )

        elif isinstance(node, ast.Name):
            if "__" in node.id or node.id in FORBIDDEN_NAMES:
                raise GuardrailViolation(
                    f"Use of restricted identifier '{node.id}' is not allowed."
                )

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if "__" in node.name or node.name.startswith("_"):
                raise GuardrailViolation(
                    f"Private/dunder definition name '{node.name}' is not allowed."
                )


_SANDBOX_RUNNER_SCRIPT = r"""
import contextlib
import io
import json
import math
import resource
import statistics
import sys

import pandas as pd

ALLOWED_MODULES = {"pandas", "statistics", "math", "json"}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are not allowed.")
    root = name.split(".", 1)[0]
    if root not in ALLOWED_MODULES:
        raise ImportError(f"Module '{name}' is not allowed.")
    return __import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}


def _to_jsonable(value):
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def main():
    payload = json.loads(sys.stdin.read())
    cpu_limit = int(payload.get("cpu_limit_seconds", 5))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))

    rows = payload.get("rows", [])
    code = payload["code"]

    namespace = {
        "__builtins__": SAFE_BUILTINS,
        "rows": rows,
        "df": pd.DataFrame(rows),
        "pd": pd,
        "pandas": pd,
        "statistics": statistics,
        "math": math,
        "json": json,
    }

    stdout_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(compile(code, "<python_analysis>", "exec"), namespace, namespace)
    except Exception as exc:
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "stdout": stdout_buf.getvalue(),
                }
            )
        )
        sys.exit(0)

    result_value = namespace.get("result")
    sys.stdout.write(
        json.dumps(
            {
                "ok": True,
                "result": _to_jsonable(result_value),
                "stdout": stdout_buf.getvalue(),
            }
        )
    )


if __name__ == "__main__":
    main()
"""


class PythonAnalysisArgs(BaseModel):
    """Validated arguments for `python_analysis`."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=10_000)
    rows: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)


class PythonAnalysisTool(BaseTool):
    """Analyst+ AST-restricted Python analysis sandbox with subprocess CPU isolation."""

    name: ClassVar[str] = "python_analysis"
    description: ClassVar[str] = (
        "Run restricted Python (pandas, statistics, math, json) over tabular `rows` "
        "(also available as DataFrame `df`) and assign the output to `result`."
    )
    args_schema: ClassVar[type[BaseModel]] = PythonAnalysisArgs
    required_permission: ClassVar[Permission] = Permission.PYTHON_ANALYSIS
    risk_level: ClassVar[ToolRisk] = ToolRisk.MEDIUM
    requires_hitl: ClassVar[bool] = False

    def __init__(
        self,
        *,
        cpu_limit_seconds: int = DEFAULT_CPU_LIMIT_SECONDS,
        wall_timeout_seconds: float = DEFAULT_WALL_TIMEOUT_SECONDS,
    ) -> None:
        self._cpu_limit_seconds = cpu_limit_seconds
        self._wall_timeout_seconds = wall_timeout_seconds

    async def run(self, principal: Principal, args: BaseModel) -> dict[str, Any]:
        params = PythonAnalysisArgs.model_validate(args)
        validate_python_ast(params.code)

        payload = json.dumps(
            {
                "code": params.code,
                "rows": params.rows,
                "cpu_limit_seconds": self._cpu_limit_seconds,
            }
        ).encode("utf-8")

        sub_env = {
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _SANDBOX_RUNNER_SCRIPT,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=sub_env,
        )

        try:
            async with asyncio.timeout(self._wall_timeout_seconds):
                stdout_bytes, stderr_bytes = await proc.communicate(payload)
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise ToolTimeoutError(
                f"Python analysis exceeded wall-clock limit ({self._wall_timeout_seconds:.1f}s)."
            ) from exc

        # SIGXCPU (-24 / 152) or SIGKILL (-9 / 137) from RLIMIT_CPU
        if proc.returncode in (-24, 152, -9, 137):
            raise ToolTimeoutError(
                f"Python analysis exceeded CPU limit ({self._cpu_limit_seconds}s)."
            )

        if proc.returncode != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise MCPError(f"Python analysis subprocess failed: {err_msg or proc.returncode}")

        try:
            response = json.loads(stdout_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise MCPError("Python analysis returned malformed output.") from exc

        if not response.get("ok"):
            raise InvalidRequest(f"Python analysis runtime error: {response.get('error')}")

        return {
            "result": response.get("result"),
            "stdout": response.get("stdout", ""),
            "row_count": len(params.rows),
        }
