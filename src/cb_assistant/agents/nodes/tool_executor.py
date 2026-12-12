"""Node: tool_executor — invokes enterprise tools exclusively through `ToolGateway`.

Why: agents never import or invoke tool functions directly. Every tool call passes
through `ToolGateway` for allowlist, RBAC, schema validation, HITL gating, timeout,
untrusted-output sanitization, and audit logging.

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.state import Evidence, SupervisorPlan, ToolCallSpec, extract_principal
from cb_assistant.domain import AccessLevel
from cb_assistant.errors import AuthzError, CBError
from cb_assistant.tools.gateway import ToolGateway

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]


def _resolve_tool_calls(state: Mapping[str, Any]) -> list[ToolCallSpec]:
    pending = state.get("pending_hitl")
    if isinstance(pending, Mapping) and pending.get("tool_name"):
        return [
            ToolCallSpec(
                name=str(pending["tool_name"]),
                args=dict(pending.get("args") or {}),
            )
        ]

    raw_plan = state.get("plan")
    if isinstance(raw_plan, Mapping) and raw_plan:
        try:
            plan = SupervisorPlan.model_validate(raw_plan)
            return list(plan.needs_tools)
        except Exception:
            return []
    return []


def make_tool_executor_node(
    gateway: ToolGateway,
    *,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `tool_executor` LangGraph node backed by `ToolGateway`."""

    async def tool_executor(state: Mapping[str, Any]) -> dict[str, Any]:
        emit_activity_event("tool_executor", "node.enter", status="started", emit=emit)
        principal = extract_principal(state)
        if principal is None:
            emit_activity_event(
                "tool_executor",
                "node.exit",
                status="error",
                detail={"reason": "missing_principal"},
                emit=emit,
            )
            return {"errors": ["tool_executor: missing or invalid principal in state"]}

        tool_calls = _resolve_tool_calls(state)
        if not tool_calls:
            emit_activity_event(
                "tool_executor",
                "node.exit",
                status="skipped",
                detail={"reason": "no_tools_requested"},
                emit=emit,
            )
            return {"pending_hitl": None}

        hitl_approved = bool(state.get("hitl_approved", False))
        results: list[dict[str, Any]] = []
        evidence: list[dict[str, Any]] = []
        errors: list[str] = []

        for idx, spec in enumerate(tool_calls):
            emit_activity_event(
                "tool_executor",
                "tool.start",
                status="started",
                detail={"tool": spec.name},
                emit=emit,
            )
            try:
                res = await gateway.execute(
                    principal,
                    spec.name,
                    spec.args,
                    hitl_approved=hitl_approved,
                )
            except AuthzError as exc:
                if exc.code == "hitl_required":
                    emit_activity_event(
                        "tool_executor",
                        "tool.end",
                        status="blocked",
                        detail={"tool": spec.name, "reason": "hitl_required"},
                        emit=emit,
                    )
                    emit_activity_event(
                        "tool_executor",
                        "node.exit",
                        status="blocked",
                        detail={"pending_hitl_tool": spec.name},
                        emit=emit,
                    )
                    return {
                        "tool_results": results,
                        "evidence": evidence,
                        "pending_hitl": {
                            "tool_name": spec.name,
                            "args": dict(spec.args),
                            "reason": exc.user_message,
                        },
                        "hitl_approved": False,
                    }

                errors.append(f"tool_executor({spec.name}:{exc.code}): {exc.user_message}")
                emit_activity_event(
                    "tool_executor",
                    "tool.end",
                    status="error",
                    detail={"tool": spec.name, "error_code": exc.code},
                    emit=emit,
                )
                continue
            except CBError as exc:
                errors.append(f"tool_executor({spec.name}:{exc.code}): {exc.user_message}")
                emit_activity_event(
                    "tool_executor",
                    "tool.end",
                    status="error",
                    detail={"tool": spec.name, "error_code": exc.code},
                    emit=emit,
                )
                continue
            except Exception as exc:
                errors.append(f"tool_executor({spec.name}): failed ({type(exc).__name__})")
                emit_activity_event(
                    "tool_executor",
                    "tool.end",
                    status="error",
                    detail={"tool": spec.name, "error_type": type(exc).__name__},
                    emit=emit,
                )
                continue

            results.append(res.model_dump(mode="json"))
            evidence.append(
                Evidence(
                    id=f"tool:{spec.name}:{idx}",
                    doc_id=f"TOOL-{spec.name.upper()}",
                    title=f"Tool output: {spec.name}",
                    section="result",
                    text=res.untrusted_text,
                    source="tool",
                    access_level=AccessLevel.INTERNAL,
                    score=1.0,
                    metadata=dict(res.metadata),
                ).model_dump(mode="json")
            )
            emit_activity_event(
                "tool_executor",
                "tool.end",
                status="ok",
                detail={"tool": spec.name, "latency_ms": res.metadata.get("latency_ms")},
                emit=emit,
            )

        status = "error" if errors and not results else "ok"
        emit_activity_event(
            "tool_executor",
            "node.exit",
            status=status,
            detail={"completed": len(results), "errors": len(errors)},
            emit=emit,
        )

        delta: dict[str, Any] = {
            "tool_results": results,
            "pending_hitl": None,
            "hitl_approved": False,
        }
        if evidence:
            delta["evidence"] = evidence
        if errors:
            delta["errors"] = errors
        return delta

    return tool_executor
