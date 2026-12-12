"""Node: retrieval agent — RBAC-filtered hybrid search via `ToolGateway`.

Why: executes knowledge-base search exclusively through `ToolGateway`
(`knowledge_search`) so RBAC access-level filtering, validation, timeouts, and
audit logging are never bypassed by agents.

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.state import Evidence, SupervisorPlan, extract_principal
from cb_assistant.domain import AccessLevel, DocumentType
from cb_assistant.errors import CBError
from cb_assistant.tools.gateway import ToolGateway

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]

_ALLOWED_FILTER_KEYS = frozenset(
    {"departments", "document_types", "created_after", "created_before", "tags", "top_n", "top_k"}
)


def _build_search_args(query: str, plan: SupervisorPlan | None) -> dict[str, Any]:
    args: dict[str, Any] = {"query": query}
    if plan is None:
        return args

    if plan.alpha is not None:
        args["alpha"] = plan.alpha
    if plan.namespaces:
        args["document_types"] = [ns.value for ns in plan.namespaces]

    for key, value in plan.filters.items():
        if key in _ALLOWED_FILTER_KEYS and value is not None:
            args[key] = value
    return args


def _hit_to_evidence(hit: Mapping[str, Any], idx: int) -> dict[str, Any]:
    doc_id = str(hit.get("doc_id") or f"DOC-{idx}")
    chunk_id = str(hit.get("chunk_id") or f"{doc_id}#{idx}")

    raw_access = str(hit.get("access_level") or AccessLevel.PUBLIC.value).lower()
    try:
        access_level = AccessLevel(raw_access)
    except ValueError:
        access_level = AccessLevel.PUBLIC

    doc_type: DocumentType | None = None
    raw_type = hit.get("document_type")
    if isinstance(raw_type, str):
        try:
            doc_type = DocumentType(raw_type.lower())
        except ValueError:
            doc_type = None

    ev = Evidence(
        id=chunk_id,
        doc_id=doc_id,
        title=str(hit.get("title") or doc_id),
        section=str(hit.get("section") or "Body"),
        text=str(hit.get("text") or ""),
        source="retrieval",
        access_level=access_level,
        document_type=doc_type,
        score=float(hit.get("score") or 0.0),
        metadata={
            "department": hit.get("department"),
            "created_date": hit.get("created_date"),
            "tags": list(hit.get("tags") or []),
        },
    )
    return ev.model_dump(mode="json")


def make_retrieval_node(
    gateway: ToolGateway,
    *,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `retrieval` LangGraph node backed by `ToolGateway`."""

    async def retrieval(state: Mapping[str, Any]) -> dict[str, Any]:
        emit_activity_event("retrieval", "node.enter", status="started", emit=emit)
        principal = extract_principal(state)
        if principal is None:
            emit_activity_event(
                "retrieval",
                "node.exit",
                status="error",
                detail={"reason": "missing_principal"},
                emit=emit,
            )
            return {"errors": ["retrieval: missing or invalid principal in state"]}

        query = str(state.get("query") or "").strip()
        raw_plan = state.get("plan")
        plan: SupervisorPlan | None = None
        if isinstance(raw_plan, Mapping) and raw_plan:
            try:
                plan = SupervisorPlan.model_validate(raw_plan)
            except Exception:
                plan = None

        search_query = query or (plan.sub_tasks[0] if plan and plan.sub_tasks else "")
        if not search_query:
            emit_activity_event(
                "retrieval",
                "node.exit",
                status="skipped",
                detail={"reason": "empty_query"},
                emit=emit,
            )
            return {}

        search_args = _build_search_args(search_query, plan)
        emit_activity_event(
            "retrieval",
            "retrieval.started",
            status="started",
            detail={
                "namespaces": search_args.get("document_types", []),
                "alpha": search_args.get("alpha"),
            },
            emit=emit,
        )

        try:
            result = await gateway.execute(principal, "knowledge_search", search_args)
        except CBError as exc:
            emit_activity_event(
                "retrieval",
                "retrieval.completed",
                status="error",
                detail={"error_code": exc.code},
                emit=emit,
            )
            emit_activity_event(
                "retrieval",
                "node.exit",
                status="error",
                detail={"error_code": exc.code},
                emit=emit,
            )
            return {"errors": [f"retrieval({exc.code}): {exc.user_message}"]}
        except Exception as exc:
            emit_activity_event(
                "retrieval",
                "retrieval.completed",
                status="error",
                detail={"error_type": type(exc).__name__},
                emit=emit,
            )
            emit_activity_event(
                "retrieval",
                "node.exit",
                status="error",
                detail={"error_type": type(exc).__name__},
                emit=emit,
            )
            return {"errors": [f"retrieval: search failed ({type(exc).__name__})"]}

        raw_hits = result.data.get("hits", []) if isinstance(result.data, Mapping) else []
        evidence = [
            _hit_to_evidence(hit, idx)
            for idx, hit in enumerate(raw_hits)
            if isinstance(hit, Mapping)
        ]

        emit_activity_event(
            "retrieval",
            "retrieval.completed",
            status="ok",
            detail={"hits": len(evidence), "doc_ids": list({e["doc_id"] for e in evidence})},
            emit=emit,
        )
        emit_activity_event(
            "retrieval",
            "node.exit",
            status="ok",
            detail={"hits": len(evidence)},
            emit=emit,
        )
        return {"evidence": evidence}

    return retrieval
