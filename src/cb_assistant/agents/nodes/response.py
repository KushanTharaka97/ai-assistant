"""Node: response agent — grounded synthesis, citation verification, and output guard.

Why: synthesizes the final response using Gemini Pro (streaming tokens to LangGraph's
`messages` stream mode), wraps all retrieved/tool data as untrusted spotlighted blocks,
verifies every `[DOC_ID]` citation against authorized evidence, and enforces Layer 4
`OutputGuard` (PII/secret redaction, brand safety, policy disclaimers).

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.state import extract_principal
from cb_assistant.auth.rbac import max_access_level
from cb_assistant.domain import AccessLevel, Citation, DocumentType, Principal
from cb_assistant.errors import CBError
from cb_assistant.llm.gemini import ainvoke_chat, get_chat_model
from cb_assistant.memory.short_term import trim_conversation_messages
from cb_assistant.security.citation_validator import EvidenceRecord, validate_citations
from cb_assistant.security.content_sanitizer import (
    SPOTLIGHTING_SYSTEM_INSTRUCTION,
    spotlight_document,
    spotlight_tool_output,
)
from cb_assistant.security.output_guard import OutputGuard

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]

_PROMPT_PATH = Path(__file__).resolve().parents[2] / "llm" / "prompts" / "response.md"


def _load_response_prompt() -> str:
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return "Provide a grounded, concise Commercial Bank response citing [DOC_ID] sources."


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item["text"] if isinstance(item, dict) and "text" in item else str(item)
            for item in content
        ]
        return " ".join(parts)
    return str(content)


def _filter_authorized_evidence(
    raw_evidence: Sequence[Any],
    principal: Principal | None,
) -> list[dict[str, Any]]:
    allowed_max = max_access_level(principal.role) if principal is not None else AccessLevel.PUBLIC
    authorized: list[dict[str, Any]] = []
    for item in raw_evidence:
        if not isinstance(item, Mapping):
            continue
        raw_level = str(item.get("access_level") or AccessLevel.PUBLIC.value).lower()
        try:
            level = AccessLevel(raw_level)
        except ValueError:
            continue
        if level <= allowed_max:
            authorized.append(dict(item))
    return authorized


def _build_citations(
    authorized_evidence: Sequence[Mapping[str, Any]],
    cited_doc_ids: Sequence[str],
) -> list[dict[str, Any]]:
    by_doc: dict[str, Mapping[str, Any]] = {}
    for ev in authorized_evidence:
        doc_id = str(ev.get("doc_id") or "")
        if not doc_id or doc_id.startswith("TOOL-"):
            continue
        if doc_id not in by_doc or float(ev.get("score") or 0.0) > float(
            by_doc[doc_id].get("score") or 0.0
        ):
            by_doc[doc_id] = ev

    ordered_ids = [d for d in cited_doc_ids if d in by_doc] or list(by_doc.keys())
    citations: list[dict[str, Any]] = []
    for doc_id in ordered_ids:
        ev = by_doc[doc_id]
        citations.append(
            Citation(
                doc_id=doc_id,
                title=str(ev.get("title") or doc_id),
                section=str(ev.get("section") or "Body"),
                score=float(ev.get("score") or 0.0),
            ).model_dump(mode="json")
        )
    return citations


def _highest_access_level(authorized_evidence: Sequence[Mapping[str, Any]]) -> AccessLevel:
    highest = AccessLevel.PUBLIC
    for ev in authorized_evidence:
        raw_level = str(ev.get("access_level") or AccessLevel.PUBLIC.value).lower()
        try:
            level = AccessLevel(raw_level)
        except ValueError:
            continue
        if level > highest:
            highest = level
    return highest


def _collect_doc_types(authorized_evidence: Sequence[Mapping[str, Any]]) -> list[DocumentType]:
    doc_types: list[DocumentType] = []
    for ev in authorized_evidence:
        raw = ev.get("document_type")
        if isinstance(raw, str):
            try:
                dt = DocumentType(raw.lower())
                if dt not in doc_types:
                    doc_types.append(dt)
            except ValueError:
                continue
    return doc_types


def _format_llm_fallback_answer(
    authorized_evidence: Sequence[Mapping[str, Any]],
) -> str:
    """Build a safe fallback answer preserving authorized retrieved sources when LLM fails."""
    lines = ["I'm having trouble reasoning right now, please try again."]
    doc_sources = [
        ev
        for ev in authorized_evidence
        if ev.get("doc_id") and not str(ev.get("doc_id")).startswith("TOOL-")
    ]
    if doc_sources:
        lines.append("\nRelevant authorized sources retrieved for your query:")
        seen: set[str] = set()
        for ev in doc_sources[:5]:
            doc_id = str(ev["doc_id"])
            if doc_id in seen:
                continue
            seen.add(doc_id)
            title = str(ev.get("title") or doc_id)
            excerpt = str(ev.get("text") or "").strip()[:180]
            lines.append(f"- [{doc_id}] {title}: {excerpt}")
    return "\n".join(lines)


def make_response_node(
    llm: Runnable[Any, BaseMessage] | None = None,
    *,
    output_guard: OutputGuard | None = None,
    timeout_seconds: float = 30.0,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `response` LangGraph node."""
    base_prompt = _load_response_prompt()
    guard = output_guard or OutputGuard()

    async def response(state: Mapping[str, Any]) -> dict[str, Any]:
        emit_activity_event("response", "node.enter", status="started", emit=emit)

        # Short-circuit if input_guard blocked the request.
        if state.get("blocked"):
            refusal = str(
                state.get("block_message")
                or "This request cannot be processed under Commercial Bank security policies."
            )
            emit_activity_event(
                "response",
                "response.generated",
                status="blocked",
                detail={"blocked": True},
                emit=emit,
            )
            emit_activity_event("response", "node.exit", status="blocked", emit=emit)
            return {
                "messages": [AIMessage(content=refusal)],
                "final_answer": refusal,
                "citations": [],
                "content_access_level": AccessLevel.PUBLIC.value,
            }

        principal = extract_principal(state)
        raw_evidence = state.get("evidence") or []
        authorized_evidence = _filter_authorized_evidence(
            raw_evidence if isinstance(raw_evidence, Sequence) else (),
            principal,
        )
        tool_results = state.get("tool_results") or []
        findings = state.get("findings")
        errors = state.get("errors") or []
        summary = str(state.get("summary") or "").strip()
        user_ctx = state.get("user_context")
        detail_level = (
            str(user_ctx.get("preferred_detail_level") or "standard")
            if isinstance(user_ctx, Mapping)
            else "standard"
        )
        query = str(state.get("query") or "").strip()

        # Build spotlighted context blocks (all external text treated as untrusted data).
        context_blocks: list[str] = [f"Preferred detail level: {detail_level}"]
        if summary:
            context_blocks.append(f"<session_summary>\n{summary}\n</session_summary>")

        for ev in authorized_evidence:
            if ev.get("source") == "tool":
                continue
            context_blocks.append(
                spotlight_document(
                    str(ev.get("doc_id") or "DOC"),
                    str(ev.get("text") or ""),
                    title=str(ev.get("title") or "") or None,
                    section=str(ev.get("section") or "") or None,
                )
            )

        if isinstance(tool_results, Sequence):
            for tr in tool_results:
                if not isinstance(tr, Mapping):
                    continue
                t_name = str(tr.get("tool_name") or "tool")
                t_body = str(tr.get("untrusted_text") or json.dumps(tr.get("data"), default=str))
                context_blocks.append(spotlight_tool_output(t_name, t_body))

        if isinstance(findings, Mapping) and findings:
            context_blocks.append(
                spotlight_tool_output("research_findings", json.dumps(findings, default=str))
            )

        if errors:
            err_lines = "\n".join(f"- {e}" for e in errors)
            context_blocks.append(
                f"Note: some upstream steps reported issues (inform the user clearly if partial):"
                f"\n{err_lines}"
            )

        messages = state.get("messages") or []
        recent = trim_conversation_messages(
            [m for m in messages if isinstance(m, BaseMessage)],
            max_tokens=1_200,
            include_system=False,
        )

        system_text = f"{base_prompt}\n\n{SPOTLIGHTING_SYSTEM_INSTRUCTION}"
        prompt_messages: list[BaseMessage] = [
            SystemMessage(content=system_text),
            *recent[:-1],
            HumanMessage(
                content=(
                    f"User question: {query or (_message_text(recent[-1]) if recent else '')}\n\n"
                    + "\n\n".join(context_blocks)
                )
            ),
        ]

        model = llm if llm is not None else get_chat_model("pro")
        try:
            ai_msg = await ainvoke_chat(model, prompt_messages, timeout_seconds=timeout_seconds)
            raw_answer = _message_text(ai_msg).strip()
        except CBError as exc:
            fallback_text = _format_llm_fallback_answer(authorized_evidence)
            citations = _build_citations(authorized_evidence, ())
            highest_level = _highest_access_level(authorized_evidence)
            emit_activity_event(
                "response",
                "response.generated",
                status="error",
                detail={"error_code": exc.code, "citations_count": len(citations)},
                emit=emit,
            )
            emit_activity_event("response", "node.exit", status="error", emit=emit)
            return {
                "messages": [AIMessage(content=fallback_text)],
                "final_answer": fallback_text,
                "citations": citations,
                "content_access_level": highest_level.value,
                "errors": [f"response({exc.code}): {exc.user_message}"],
            }
        except Exception as exc:
            fallback_text = "I encountered an unexpected error while generating the response."
            emit_activity_event(
                "response",
                "response.generated",
                status="error",
                detail={"error_type": type(exc).__name__},
                emit=emit,
            )
            emit_activity_event("response", "node.exit", status="error", emit=emit)
            return {
                "messages": [AIMessage(content=fallback_text)],
                "final_answer": fallback_text,
                "citations": [],
                "content_access_level": AccessLevel.PUBLIC.value,
                "errors": [f"response: generation failed ({type(exc).__name__})"],
            }

        # Layer 5/6: Citation verification against authorized evidence.
        cited_doc_ids: tuple[str, ...] = ()
        checked_answer = raw_answer
        if principal is not None and authorized_evidence:
            ev_records = [
                EvidenceRecord(
                    doc_id=str(ev["doc_id"]),
                    access_level=AccessLevel(
                        str(ev.get("access_level") or AccessLevel.PUBLIC.value).lower()
                    ),
                    title=str(ev.get("title") or "") or None,
                    excerpt=str(ev.get("text") or "")[:200] or None,
                )
                for ev in authorized_evidence
                if ev.get("doc_id")
            ]
            cit_res = validate_citations(
                raw_answer,
                principal=principal,
                evidence=ev_records,
                retry_count=0,
                max_retries=1,
            )
            checked_answer = cit_res.answer
            cited_doc_ids = cit_res.cited_doc_ids

        # Layer 4: Output guard (secret/PII redaction, brand tone, policy disclaimer).
        doc_types = _collect_doc_types(authorized_evidence)
        guard_res = guard.check(checked_answer, document_types=doc_types)
        final_text = guard_res.text

        citations = _build_citations(authorized_evidence, cited_doc_ids)
        highest_level = _highest_access_level(authorized_evidence)

        emit_activity_event(
            "response",
            "response.generated",
            status="ok",
            detail={
                "citations_count": len(citations),
                "disclaimer_added": guard_res.disclaimer_added,
                "output_guard_passed": guard_res.passed,
            },
            emit=emit,
        )
        emit_activity_event("response", "node.exit", status="ok", emit=emit)
        return {
            "messages": [AIMessage(content=final_text)],
            "final_answer": final_text,
            "citations": citations,
            "content_access_level": highest_level.value,
        }

    return response
