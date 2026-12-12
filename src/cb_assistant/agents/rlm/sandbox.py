"""AST-validated restricted interpreter for RLM Python search plans.

Why: executing LLM-generated Python plans via raw `eval`/`exec` creates severe
sandbox-escape risks. This module validates the AST against a strict allowlist
(rejecting imports, dunder/private attributes, `while`, `async/await`, `lambda`,
`class`/`def`, and dangerous builtins) and evaluates the validated AST directly
with explicit step and loop-iteration caps and zero `eval`/`exec`.

Task: T09  (see docs/todo/T09-*.md)
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from langsmith import traceable

from cb_assistant.errors import GuardrailViolation
from cb_assistant.observability.langsmith import redact_trace_payload

MAX_PLAN_CHARS = 4_000
MAX_STEPS = 2_000
MAX_LOOP_ITERATIONS = 500

ALLOWED_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "id",
        "doc_id",
        "title",
        "department",
        "document_type",
        "access_level",
        "created_date",
        "severity",
        "tags",
        "sections",
        "task",
        "doc_ids",
        "depth",
        "group_by",
    }
)

_SAFE_PURE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "len": len,
    "list": list,
    "set": set,
    "tuple": tuple,
    "dict": dict,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "min": min,
    "max": max,
    "sum": sum,
    "any": any,
    "all": all,
    "sorted": sorted,
    "enumerate": enumerate,
    "range": range,
}

_FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "super",
        "input",
        "breakpoint",
        "memoryview",
    }
)

_ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.Assign,
    ast.AugAssign,
    ast.Expr,
    ast.For,
    ast.If,
    ast.IfExp,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Call,
    ast.keyword,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Constant,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.Not: operator.not_,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}


class SandboxViolation(GuardrailViolation):
    """Raised when an RLM Python plan violates AST or runtime sandbox rules."""

    code = "sandbox_violation"
    user_message = "Generated research plan was rejected by the security sandbox."
    retryable = False


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of running a validated RLM Python plan in the sandbox."""

    result: Any
    variables: dict[str, Any]
    steps_executed: int


class _BreakLoop(Exception):
    pass


class _ContinueLoop(Exception):
    pass


def validate_plan_ast(
    code: str,
    *,
    allowed_helpers: frozenset[str] | set[str],
) -> ast.Module:
    """Parse and validate `code` against the strict RLM sandbox AST allowlist."""
    if not code or not code.strip():
        raise SandboxViolation("RLM plan must be non-empty.")
    if len(code) > MAX_PLAN_CHARS:
        raise SandboxViolation(f"RLM plan exceeds maximum length ({MAX_PLAN_CHARS} chars).")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxViolation(f"RLM plan has invalid Python syntax: {exc.msg}") from exc

    allowed_calls = set(allowed_helpers) | set(_SAFE_PURE_FUNCTIONS)

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise SandboxViolation(
                f"Disallowed Python construct in RLM plan: {type(node).__name__}"
            )
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id in _FORBIDDEN_NAMES:
                raise SandboxViolation(f"Disallowed identifier in RLM plan: {node.id!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxViolation(
                    f"Disallowed private/dunder attribute access: '.{node.attr}'"
                )
            if node.attr not in ALLOWED_ATTRIBUTES:
                raise SandboxViolation(f"Attribute '.{node.attr}' is not allowlisted.")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise SandboxViolation("Only direct calls to allowlisted helper names are allowed.")
            if node.func.id not in allowed_calls:
                raise SandboxViolation(f"Call to non-allowlisted function: {node.func.id!r}")
            for kw in node.keywords:
                if kw.arg is None:
                    raise SandboxViolation("Keyword argument unpacking (**kwargs) is disallowed.")

    return tree


class _PlanEvaluator:
    """Direct AST evaluator with step and loop-iteration limits (no `eval`/`exec`)."""

    def __init__(
        self,
        helpers: Mapping[str, Callable[..., Any]],
        *,
        max_steps: int = MAX_STEPS,
        max_loop_iterations: int = MAX_LOOP_ITERATIONS,
    ) -> None:
        self._callables: dict[str, Callable[..., Any]] = {
            **_SAFE_PURE_FUNCTIONS,
            **helpers,
        }
        self._max_steps = max_steps
        self._max_loop_iterations = max_loop_iterations
        self.steps = 0

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > self._max_steps:
            raise SandboxViolation(f"RLM plan exceeded max execution steps ({self._max_steps}).")

    def execute_module(self, tree: ast.Module) -> dict[str, Any]:
        env: dict[str, Any] = {}
        for stmt in tree.body:
            self._exec_stmt(stmt, env)
        return env

    def _assign_target(self, target: ast.AST, value: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            if target.id.startswith("_") or target.id in _FORBIDDEN_NAMES:
                raise SandboxViolation(f"Disallowed assignment target: {target.id!r}")
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            seq = list(value)
            if len(seq) != len(target.elts):
                raise SandboxViolation("Unpacking length mismatch in RLM plan.")
            for elt, item in zip(target.elts, seq, strict=True):
                self._assign_target(elt, item, env)
            return
        raise SandboxViolation(f"Unsupported assignment target: {type(target).__name__}")

    def _exec_stmt(self, stmt: ast.stmt, env: dict[str, Any]) -> None:
        self._tick()
        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value, env)
            for target in stmt.targets:
                self._assign_target(target, val, env)
        elif isinstance(stmt, ast.AugAssign):
            if not isinstance(stmt.target, ast.Name):
                raise SandboxViolation("Augmented assignment only supports simple variables.")
            current = self._eval_expr(stmt.target, env)
            rhs = self._eval_expr(stmt.value, env)
            op_fn = _BIN_OPS.get(type(stmt.op))
            if op_fn is None:
                raise SandboxViolation(f"Unsupported operator: {type(stmt.op).__name__}")
            env[stmt.target.id] = op_fn(current, rhs)
        elif isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value, env)
        elif isinstance(stmt, ast.Pass):
            return
        elif isinstance(stmt, ast.Break):
            raise _BreakLoop
        elif isinstance(stmt, ast.Continue):
            raise _ContinueLoop
        elif isinstance(stmt, ast.If):
            branch = stmt.body if self._eval_expr(stmt.test, env) else stmt.orelse
            for child in branch:
                self._exec_stmt(child, env)
        elif isinstance(stmt, ast.For):
            iterable = self._eval_expr(stmt.iter, env)
            iterations = 0
            for item in iterable:
                iterations += 1
                if iterations > self._max_loop_iterations:
                    raise SandboxViolation(
                        f"Loop exceeded max iterations ({self._max_loop_iterations})."
                    )
                self._assign_target(stmt.target, item, env)
                try:
                    for child in stmt.body:
                        self._exec_stmt(child, env)
                except _ContinueLoop:
                    continue
                except _BreakLoop:
                    break
        else:
            raise SandboxViolation(f"Disallowed statement: {type(stmt).__name__}")

    def _eval_comp_generators(
        self,
        generators: list[ast.comprehension],
        env: dict[str, Any],
        emit: Callable[[dict[str, Any]], None],
    ) -> None:
        if not generators:
            emit(env)
            return

        gen = generators[0]
        rest = generators[1:]
        iterable = self._eval_expr(gen.iter, env)
        iterations = 0
        for item in iterable:
            iterations += 1
            if iterations > self._max_loop_iterations:
                raise SandboxViolation(
                    f"Comprehension exceeded max iterations ({self._max_loop_iterations})."
                )
            self._tick()
            local_env = dict(env)
            self._assign_target(gen.target, item, local_env)
            if all(self._eval_expr(cond, local_env) for cond in gen.ifs):
                self._eval_comp_generators(rest, local_env, emit)

    def _eval_expr(self, node: ast.AST, env: dict[str, Any]) -> Any:
        self._tick()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in self._callables:
                return self._callables[node.id]
            raise SandboxViolation(f"Undefined variable in RLM plan: {node.id!r}")
        if isinstance(node, ast.List):
            return [self._eval_expr(e, env) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(e, env) for e in node.elts)
        if isinstance(node, ast.Set):
            return {self._eval_expr(e, env) for e in node.elts}
        if isinstance(node, ast.Dict):
            return {
                self._eval_expr(k, env): self._eval_expr(v, env)
                for k, v in zip(node.keys, node.values, strict=True)
                if k is not None
            }
        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    parts.append(str(self._eval_expr(part.value, env)))
                else:
                    parts.append(str(self._eval_expr(part, env)))
            return "".join(parts)
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in ALLOWED_ATTRIBUTES:
                raise SandboxViolation(f"Attribute '.{node.attr}' is not allowlisted.")
            obj = self._eval_expr(node.value, env)
            return getattr(obj, node.attr)
        if isinstance(node, ast.Subscript):
            obj = self._eval_expr(node.value, env)
            if isinstance(node.slice, ast.Slice):
                lower = self._eval_expr(node.slice.lower, env) if node.slice.lower else None
                upper = self._eval_expr(node.slice.upper, env) if node.slice.upper else None
                step = self._eval_expr(node.slice.step, env) if node.slice.step else None
                return obj[slice(lower, upper, step)]
            return obj[self._eval_expr(node.slice, env)]
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in self._callables:
                raise SandboxViolation("Disallowed call target in RLM plan.")
            fn = self._callables[node.func.id]
            args = [self._eval_expr(a, env) for a in node.args]
            kwargs = {kw.arg: self._eval_expr(kw.value, env) for kw in node.keywords if kw.arg}
            return fn(*args, **kwargs)
        if isinstance(node, ast.BinOp):
            op_fn = _BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise SandboxViolation(f"Unsupported binary op: {type(node.op).__name__}")
            return op_fn(self._eval_expr(node.left, env), self._eval_expr(node.right, env))
        if isinstance(node, ast.UnaryOp):
            op_fn = _UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise SandboxViolation(f"Unsupported unary op: {type(node.op).__name__}")
            return op_fn(self._eval_expr(node.operand, env))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                val: Any = True
                for operand in node.values:
                    val = self._eval_expr(operand, env)
                    if not val:
                        return val
                return val
            val = False
            for operand in node.values:
                val = self._eval_expr(operand, env)
                if val:
                    return val
            return val
        if isinstance(node, ast.Compare):
            left = self._eval_expr(node.left, env)
            for op_node, comp in zip(node.ops, node.comparators, strict=True):
                right = self._eval_expr(comp, env)
                cmp_fn = _CMP_OPS.get(type(op_node))
                if cmp_fn is None:
                    raise SandboxViolation(f"Unsupported comparison: {type(op_node).__name__}")
                if not cmp_fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return (
                self._eval_expr(node.body, env)
                if self._eval_expr(node.test, env)
                else self._eval_expr(node.orelse, env)
            )
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            out_list: list[Any] = []
            self._eval_comp_generators(
                node.generators,
                env,
                lambda local: out_list.append(self._eval_expr(node.elt, local)),
            )
            return out_list
        if isinstance(node, ast.SetComp):
            out_set: set[Any] = set()
            self._eval_comp_generators(
                node.generators,
                env,
                lambda local: out_set.add(self._eval_expr(node.elt, local)),
            )
            return out_set
        if isinstance(node, ast.DictComp):
            out_dict: dict[Any, Any] = {}
            self._eval_comp_generators(
                node.generators,
                env,
                lambda local: out_dict.__setitem__(
                    self._eval_expr(node.key, local),
                    self._eval_expr(node.value, local),
                ),
            )
            return out_dict

        raise SandboxViolation(f"Unsupported expression: {type(node).__name__}")


@traceable(
    run_type="chain",
    name="rlm_sandbox",
    process_inputs=redact_trace_payload,
    process_outputs=redact_trace_payload,
)
def execute_sandboxed_plan(
    code: str,
    helpers: Mapping[str, Callable[..., Any]],
    *,
    max_steps: int = MAX_STEPS,
    max_loop_iterations: int = MAX_LOOP_ITERATIONS,
) -> SandboxResult:
    """Validate and execute an RLM Python search plan with whitelisted sync helpers."""
    tree = validate_plan_ast(code, allowed_helpers=set(helpers.keys()))
    evaluator = _PlanEvaluator(
        helpers,
        max_steps=max_steps,
        max_loop_iterations=max_loop_iterations,
    )
    variables = evaluator.execute_module(tree)
    result = variables.get("result")
    return SandboxResult(
        result=result,
        variables=variables,
        steps_executed=evaluator.steps,
    )
