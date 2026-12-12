"""Node: validator — grounding, evidence sufficiency, and belt-and-braces RBAC verification.

Why: verifies collected evidence before response synthesis, rejects any over-clearance
evidence, and triggers a bounded retry loop back to `supervisor` (`retries <= 2`) when
grounding is insufficient.

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.state import ValidationResult, extract_principal
from cb_assistant.domain import AccessLevel
from cb_assistant.security.citation_validator import EvidenceRecord, validate_evidence_access

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]

MAX_VALIDATION_RETRIES = 2


def _to_evidence_records(raw_evidence: Sequence[Any]) -> list[EvidenceRecord]:
    records: list[EvidenceRecord] = []
    for item in raw_evidence:
        if not isinstance(item, Mapping):
            continue
        doc_id = str(item.get("doc_id") or "").strip()
        if not doc_id:
            continue
        raw_level = str(item.get("access_level") or AccessLevel.PUBLIC.value).lower()
        try:
            level = AccessLevel(raw_level)
        except ValueError:
            level = AccessLevel.RESTRICTED
        records.append(
            EvidenceRecord(
                doc_id=doc_id,
                access_level=level,
                title=str(item.get("title") or "") or None,
                excerpt=str(item.get("text") or "")[:200] or None,
            )
        )
    return records


def make_validator_node(
    *,
    max_retries: int = MAX_VALIDATION_RETRIES,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `validator` LangGraph node with bounded retry control."""

    async def validator(state: Mapping[str, Any]) -> dict[str, Any]:
        retries = int(state.get("retries", 0) or 0)
        emit_activity_event(
            "validator",
            "node.enter",
            status="started",
            detail={"retries": retries, "max_retries": max_retries},
            emit=emit,
        )

        principal = extract_principal(state)
        if principal is None:
            result = ValidationResult(
                passed=False,
                reasons=["Missing authenticated principal"],
                critique="Cannot validate evidence without verified principal.",
                degraded=True,
            )
            emit_activity_event(
                "validator",
                "validation.completed",
                status="error",
                detail={"passed": False, "reason": "missing_principal"},
                emit=emit,
            )
            emit_activity_event("validator", "node.exit", status="error", emit=emit)
            return {
                "validation": result.model_dump(mode="json"),
                "errors": ["validator: missing or invalid principal in state"],
            }

        route = str(state.get("route") or "retrieval")
        raw_evidence = state.get("evidence") or []
        tool_results = state.get("tool_results") or []
        findings = state.get("findings")
        existing_errors = state.get("errors") or []

        evidence_records = _to_evidence_records(
            raw_evidence if isinstance(raw_evidence, Sequence) else ()
        )

        reasons: list[str] = []
        critique_parts: list[str] = []

        # 1. Belt-and-braces RBAC clearance check across all collected evidence.
        unauthorized_ids = list(validate_evidence_access(principal, evidence_records))
        if unauthorized_ids:
            reasons.append(
                f"Evidence exceeds clearance for role {principal.role.value}: "
                f"{', '.join(unauthorized_ids)}"
            )
            critique_parts.append(
                "Over-clearance documents were detected and must be excluded; re-run with "
                "authorized sources only."
            )

        authorized_count = len(evidence_records) - len(unauthorized_ids)

        # 2. Grounding / evidence sufficiency check per route.
        if route == "retrieval" and authorized_count == 0:
            reasons.append("No authorized evidence retrieved for knowledge query.")
            critique_parts.append(
                "Broaden search query keywords, remove overly narrow filters, or expand namespaces."
            )
        elif route == "tool" and not tool_results and authorized_count == 0:
            reasons.append("No tool results were produced.")
            critique_parts.append(
                "Verify tool parameters or fall back to knowledge retrieval if tools failed."
            )
        elif route == "research" and not findings and authorized_count == 0:
            reasons.append("Research produced no findings or supporting evidence.")
            critique_parts.append(
                "Broaden research scope or fall back to targeted knowledge retrieval."
            )

        # If upstream already recorded fatal errors and retries are exhausted, degrade cleanly.
        if not reasons:
            verdict = ValidationResult(passed=True)
            emit_activity_event(
                "validator",
                "validation.completed",
                status="ok",
                detail={"passed": True, "evidence_count": authorized_count},
                emit=emit,
            )
            emit_activity_event(
                "validator",
                "node.exit",
                status="ok",
                detail={"passed": True},
                emit=emit,
            )
            return {"validation": verdict.model_dump(mode="json")}

        can_retry = retries < max_retries and not (route == "tool" and existing_errors)
        next_retries = retries + 1 if can_retry else retries
        verdict = ValidationResult(
            passed=False,
            reasons=reasons,
            critique=" ".join(critique_parts),
            unauthorized_doc_ids=unauthorized_ids,
            degraded=not can_retry,
        )

        status = "retry" if can_retry else "error"
        emit_activity_event(
            "validator",
            "validation.completed",
            status=status,
            detail={
                "passed": False,
                "retries": next_retries,
                "can_retry": can_retry,
                "reasons": reasons,
            },
            emit=emit,
        )
        emit_activity_event(
            "validator",
            "node.exit",
            status=status,
            detail={"retries": next_retries, "degraded": verdict.degraded},
            emit=emit,
        )
        return {
            "validation": verdict.model_dump(mode="json"),
            "retries": next_retries,
        }

    return validator
