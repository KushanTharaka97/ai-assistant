"""HITL node: `interrupt()` before high-risk/admin tool execution; resume with approve/reject.

Why: high-risk tools (such as `reindex_documents` or `get_audit_log`) must pause the
graph until an authenticated Admin explicitly approves or rejects via `Command(resume=...)`.
Every decision is audited with the approver ID and fails closed on non-Admin or malformed
resume payloads.

Production note: in production (`allow_self_approval=False`), a requester cannot approve
their own HITL request; in demo mode (`allow_self_approval=True`), self-approval by an
Admin is permitted for single-user demonstrations.

Task: T10  (see docs/todo/T10-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.state import extract_principal
from cb_assistant.domain import Department, Principal, Role
from cb_assistant.observability.audit import AuditEvent, AuditLogger

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]


class ApprovalDecision(BaseModel):
    """Validated payload passed via `Command(resume=...)` to resume a HITL interrupt."""

    model_config = ConfigDict(frozen=True)

    approve: bool
    approver_id: str = Field(min_length=1)
    approver_role: Role
    comment: str = ""


def _parse_pending_hitl(state: Mapping[str, Any]) -> tuple[str, dict[str, Any], str] | None:
    pending = state.get("pending_hitl")
    if not isinstance(pending, Mapping):
        return None
    tool_name = str(pending.get("tool_name") or "").strip()
    if not tool_name:
        return None
    args = dict(pending.get("args") or {})
    reason = str(
        pending.get("reason")
        or f"Tool '{tool_name}' requires explicit administrator approval before execution."
    )
    return tool_name, args, reason


async def _record_hitl_audit(
    audit_logger: AuditLogger,
    *,
    principal: Principal | None,
    tool_name: str,
    decision: str,
    outcome: str,
    approver_id: str,
    comment: str,
    error_code: str | None = None,
) -> None:
    event = AuditEvent(
        event_type="authz_decision",
        user_id=principal.user_id if principal is not None else "unknown",
        role=principal.role.value if principal is not None else "unknown",
        department=(
            principal.department.value
            if principal is not None
            else Department.SECURITY.value
        ),
        tool_name=tool_name,
        outcome="allowed" if outcome == "allowed" else "denied",
        args_summary={
            "approver_id": approver_id,
            "decision": decision,
            "comment": comment,
        },
        error_code=error_code,
    )
    await audit_logger.record(event)


def make_human_approval_node(
    audit_logger: AuditLogger | None = None,
    *,
    allow_self_approval: bool = True,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `human_approval` node backed by LangGraph `interrupt()`.

    Requires a checkpointer (`AsyncSqliteSaver`) and stable `thread_id`.
    """
    active_audit = audit_logger or AuditLogger()

    async def human_approval(state: Mapping[str, Any]) -> dict[str, Any]:
        emit_activity_event("human_approval", "node.enter", status="started", emit=emit)
        principal = extract_principal(state)
        parsed_pending = _parse_pending_hitl(state)

        if parsed_pending is None:
            emit_activity_event(
                "human_approval",
                "node.exit",
                status="skipped",
                detail={"reason": "no_pending_hitl"},
                emit=emit,
            )
            return {"pending_hitl": None, "hitl_approved": False}

        tool_name, args, reason = parsed_pending

        # Emit approval.required before pausing so SSE/UI can present Approve/Reject controls.
        interrupt_payload = {
            "tool": tool_name,
            "args": args,
            "reason": reason,
        }
        emit_activity_event(
            "human_approval",
            "approval.required",
            status="blocked",
            detail=interrupt_payload,
            emit=emit,
        )

        # Pause graph execution until resumed with `Command(resume={...})`.
        raw_decision = interrupt(interrupt_payload)

        # Validate resume payload (fail closed on malformed input).
        try:
            decision = ApprovalDecision.model_validate(raw_decision)
        except ValidationError:
            await _record_hitl_audit(
                active_audit,
                principal=principal,
                tool_name=tool_name,
                decision="rejected_invalid_payload",
                outcome="denied",
                approver_id="unknown",
                comment="",
                error_code="invalid_approval_payload",
            )
            emit_activity_event(
                "human_approval",
                "approval.resolved",
                status="blocked",
                detail={"tool": tool_name, "approved": False, "reason": "invalid_payload"},
                emit=emit,
            )
            emit_activity_event("human_approval", "node.exit", status="blocked", emit=emit)
            return {
                "pending_hitl": None,
                "hitl_approved": False,
                "blocked": True,
                "block_message": (
                    f"Action cancelled: approval payload for '{tool_name}' was invalid."
                ),
            }

        # Enforce Admin-only approval (fail closed).
        if decision.approver_role != Role.ADMIN:
            await _record_hitl_audit(
                active_audit,
                principal=principal,
                tool_name=tool_name,
                decision="rejected_non_admin",
                outcome="denied",
                approver_id=decision.approver_id,
                comment=decision.comment,
                error_code="approver_not_admin",
            )
            emit_activity_event(
                "human_approval",
                "approval.resolved",
                status="blocked",
                detail={
                    "tool": tool_name,
                    "approved": False,
                    "approver_id": decision.approver_id,
                    "reason": "approver_not_admin",
                },
                emit=emit,
            )
            emit_activity_event("human_approval", "node.exit", status="blocked", emit=emit)
            return {
                "pending_hitl": None,
                "hitl_approved": False,
                "blocked": True,
                "block_message": (
                    f"Action cancelled: only an Admin may approve '{tool_name}'."
                ),
            }

        # Enforce separation of duties in production mode.
        if (
            not allow_self_approval
            and principal is not None
            and decision.approver_id == principal.user_id
        ):
            await _record_hitl_audit(
                active_audit,
                principal=principal,
                tool_name=tool_name,
                decision="rejected_self_approval",
                outcome="denied",
                approver_id=decision.approver_id,
                comment=decision.comment,
                error_code="self_approval_forbidden",
            )
            emit_activity_event(
                "human_approval",
                "approval.resolved",
                status="blocked",
                detail={
                    "tool": tool_name,
                    "approved": False,
                    "approver_id": decision.approver_id,
                    "reason": "self_approval_forbidden",
                },
                emit=emit,
            )
            emit_activity_event("human_approval", "node.exit", status="blocked", emit=emit)
            return {
                "pending_hitl": None,
                "hitl_approved": False,
                "blocked": True,
                "block_message": (
                    f"Action cancelled: requester cannot approve their own '{tool_name}' request."
                ),
            }

        # Explicit rejection.
        if not decision.approve:
            await _record_hitl_audit(
                active_audit,
                principal=principal,
                tool_name=tool_name,
                decision="rejected",
                outcome="denied",
                approver_id=decision.approver_id,
                comment=decision.comment,
                error_code="hitl_rejected",
            )
            emit_activity_event(
                "human_approval",
                "approval.resolved",
                status="blocked",
                detail={
                    "tool": tool_name,
                    "approved": False,
                    "approver_id": decision.approver_id,
                },
                emit=emit,
            )
            emit_activity_event("human_approval", "node.exit", status="blocked", emit=emit)
            suffix = f" ({decision.comment})" if decision.comment.strip() else ""
            return {
                "pending_hitl": None,
                "hitl_approved": False,
                "blocked": True,
                "block_message": f"Action cancelled by administrator for '{tool_name}'{suffix}.",
            }

        # Explicit Admin approval -> route back to tool_executor, which runs once & clears state.
        await _record_hitl_audit(
            active_audit,
            principal=principal,
            tool_name=tool_name,
            decision="approved",
            outcome="allowed",
            approver_id=decision.approver_id,
            comment=decision.comment,
        )
        emit_activity_event(
            "human_approval",
            "approval.resolved",
            status="ok",
            detail={
                "tool": tool_name,
                "approved": True,
                "approver_id": decision.approver_id,
            },
            emit=emit,
        )
        emit_activity_event("human_approval", "node.exit", status="ok", emit=emit)
        return {
            "hitl_approved": True,
            "blocked": False,
            "block_message": "",
        }

    return human_approval
