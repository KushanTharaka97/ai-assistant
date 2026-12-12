"""Research Agent: orchestrates explore -> plan -> batch -> recurse -> aggregate with budgets.

Why: implements the RLM workflow as a LangGraph node (`make_research_node`) matching
`GraphDependencies.research_node`. Keeps the AST sandbox pure/sync while executing
deferred `SubAgentTask` batches concurrently with bounded recursion up to `RLM_MAX_DEPTH`,
strict RBAC filtering, spotlighted section inputs, and partial-failure resilience.

Task: T09  (see docs/todo/T09-*.md)
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.constants import TAG_NOSTREAM

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.rlm.aggregator import BatchFinding, aggregate_findings
from cb_assistant.agents.rlm.budget import RLMBudget, RLMBudgetExceeded
from cb_assistant.agents.rlm.helpers import (
    AggregateRequest,
    DocumentCatalog,
    SubAgentTask,
    batch_items,
    build_sandbox_helpers,
)
from cb_assistant.agents.rlm.planner import generate_search_plan
from cb_assistant.agents.rlm.sandbox import execute_sandboxed_plan
from cb_assistant.agents.state import Evidence, extract_principal
from cb_assistant.auth.rbac import Permission, has_permission
from cb_assistant.config import Settings, get_settings
from cb_assistant.domain import DocumentType, Principal
from cb_assistant.errors import CBError
from cb_assistant.llm.gemini import ainvoke_chat, get_chat_model
from cb_assistant.security.content_sanitizer import SPOTLIGHTING_SYSTEM_INSTRUCTION

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]

_BATCH_PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "llm" / "prompts" / "rlm_batch_analyzer.md"
)
_JSON_ARRAY_RE = re.compile(r"```(?:json)?\s*(\[.*?\])\s*```", re.DOTALL)


def _load_batch_prompt() -> str:
    try:
        return _BATCH_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return (
            "Return ONLY a JSON array of objects with keys: "
            "doc_id, root_cause_category, impact, resolution, evidence_quote."
        )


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


def _parse_batch_findings(raw_text: str, allowed_doc_ids: set[str]) -> list[BatchFinding]:
    text = raw_text.strip()
    match = _JSON_ARRAY_RE.search(text)
    candidate = match.group(1) if match else text
    if not candidate.startswith("["):
        start = candidate.find("[")
        end = candidate.rfind("]")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    parsed = json.loads(candidate)
    if not isinstance(parsed, list):
        raise ValueError("Batch analyzer did not return a JSON array.")

    findings: list[BatchFinding] = []
    for item in parsed:
        if not isinstance(item, Mapping):
            continue
        finding = BatchFinding.model_validate(item)
        if finding.doc_id in allowed_doc_ids:
            findings.append(finding)
    return findings


def _extract_tasks(sandbox_result: Any) -> tuple[tuple[SubAgentTask, ...], str]:
    if isinstance(sandbox_result, AggregateRequest):
        return sandbox_result.tasks, sandbox_result.group_by
    if isinstance(sandbox_result, SubAgentTask):
        return (sandbox_result,), "root_cause_category"
    if isinstance(sandbox_result, Sequence) and not isinstance(sandbox_result, (str, bytes)):
        tasks = tuple(item for item in sandbox_result if isinstance(item, SubAgentTask))
        return tasks, "root_cause_category"
    return (), "root_cause_category"


def _resolve_today(today: date | None, settings: Settings | None) -> date:
    if today is not None:
        return today
    if settings is not None:
        return settings.assumed_today
    try:
        return get_settings().assumed_today
    except Exception:
        return date(2026, 12, 12)


def _make_budget(settings: Settings | None) -> RLMBudget:
    if settings is not None:
        return RLMBudget.from_settings(settings)
    try:
        return RLMBudget.from_settings()
    except Exception:
        return RLMBudget()


async def _run_batch_task(
    task: SubAgentTask,
    *,
    principal: Principal,
    catalog: DocumentCatalog,
    budget: RLMBudget,
    batch_model: Runnable[Any, BaseMessage],
    batch_system_prompt: str,
    emit: EventEmitter | None,
) -> tuple[list[BatchFinding], int, list[str]]:
    """Execute one `SubAgentTask`, recursing at `depth + 1` when oversized and within budget."""
    budget.check_timeout()
    budget.check_depth(task.depth)

    if not task.doc_ids:
        return [], 0, []

    # True bounded recursion: decompose oversized batches up to `RLM_MAX_DEPTH`.
    if len(task.doc_ids) > budget.batch_size and task.depth < budget.max_depth:
        sub_tasks = [
            SubAgentTask(
                task=task.task,
                doc_ids=tuple(chunk),
                depth=task.depth + 1,
                sections=task.sections,
            )
            for chunk in batch_items(task.doc_ids, size=budget.batch_size)
        ]
        raw_outcomes = await asyncio.gather(
            *[
                _run_batch_task(
                    sub,
                    principal=principal,
                    catalog=catalog,
                    budget=budget,
                    batch_model=batch_model,
                    batch_system_prompt=batch_system_prompt,
                    emit=emit,
                )
                for sub in sub_tasks
            ],
            return_exceptions=True,
        )
        findings: list[BatchFinding] = []
        failed = 0
        reasons: list[str] = []
        for outcome in raw_outcomes:
            if isinstance(outcome, BaseException):
                failed += 1
                reasons.append(str(outcome))
            else:
                sub_f, sub_failed, sub_reasons = outcome
                findings.extend(sub_f)
                failed += sub_failed
                reasons.extend(sub_reasons)
        return findings, failed, reasons

    call_no = budget.consume_subagent_call(task.depth)
    emit_activity_event(
        "research",
        "rlm.batch_started",
        status="started",
        detail={
            "call": call_no,
            "depth": task.depth,
            "doc_ids": list(task.doc_ids),
        },
        emit=emit,
    )

    doc_blocks: list[str] = []
    authorized_ids: set[str] = set()
    for doc_id in task.doc_ids:
        sections = catalog.get_sections(principal, doc_id, task.sections, spotlight=True)
        if not sections:
            continue
        authorized_ids.add(doc_id)
        joined = "\n\n".join(sections.values())
        doc_blocks.append(f"### Document {doc_id}\n{joined}")

    if not authorized_ids:
        emit_activity_event(
            "research",
            "rlm.batch_finished",
            status="skipped",
            detail={"call": call_no, "depth": task.depth, "reason": "no_authorized_docs"},
            emit=emit,
        )
        return [], 0, []

    prompt_messages = [
        SystemMessage(content=f"{batch_system_prompt}\n\n{SPOTLIGHTING_SYSTEM_INSTRUCTION}"),
        HumanMessage(
            content=(
                f"Task: {task.task}\n"
                f"Documents in this batch: {', '.join(sorted(authorized_ids))}\n\n"
                + "\n\n".join(doc_blocks)
            )
        ),
    ]

    try:
        remaining = max(1.0, budget.remaining_seconds())
        response = await ainvoke_chat(batch_model, prompt_messages, timeout_seconds=remaining)
        parsed = _parse_batch_findings(_message_text(response), authorized_ids)
    except Exception as exc:
        emit_activity_event(
            "research",
            "rlm.batch_finished",
            status="error",
            detail={
                "call": call_no,
                "depth": task.depth,
                "doc_ids": list(task.doc_ids),
                "error_type": type(exc).__name__,
            },
            emit=emit,
        )
        return [], 1, [f"Batch {call_no} ({', '.join(task.doc_ids)}): {type(exc).__name__}"]

    emit_activity_event(
        "research",
        "rlm.batch_finished",
        status="ok",
        detail={
            "call": call_no,
            "depth": task.depth,
            "doc_ids": list(task.doc_ids),
            "findings_count": len(parsed),
        },
        emit=emit,
    )
    return parsed, 0, []


def _build_research_evidence(
    findings: Sequence[BatchFinding],
    *,
    principal: Principal,
    catalog: DocumentCatalog,
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for finding in findings:
        meta = catalog.get_doc_meta(principal, finding.doc_id)
        if meta is None:
            continue
        doc_type: DocumentType | None = None
        try:
            doc_type = DocumentType(meta.document_type)
        except ValueError:
            doc_type = None

        summary_text = (
            f"Root cause: {finding.root_cause_category}. "
            f"Impact: {finding.impact} "
            f"Resolution: {finding.resolution} "
            f"Quote: {finding.evidence_quote}"
        ).strip()
        ev = Evidence(
            id=f"rlm:{meta.doc_id}",
            doc_id=meta.doc_id,
            title=meta.title,
            section="Root Cause & Impact",
            text=summary_text,
            source="research",
            access_level=meta.access_level,
            document_type=doc_type,
            score=1.0,
            metadata={
                "department": meta.department,
                "created_date": meta.created_date.isoformat(),
                "root_cause_category": finding.root_cause_category,
            },
        )
        evidence.append(ev.model_dump(mode="json"))
    return evidence


def make_research_node(
    *,
    catalog: DocumentCatalog | None = None,
    planner_llm: Runnable[Any, BaseMessage] | None = None,
    batch_llm: Runnable[Any, BaseMessage] | None = None,
    settings: Settings | None = None,
    today: date | None = None,
    budget_factory: Callable[[], RLMBudget] | None = None,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `research` (RLM) node matching `GraphDependencies.research_node`."""
    active_catalog = catalog or DocumentCatalog()
    batch_system_prompt = _load_batch_prompt()

    async def research(state: Mapping[str, Any]) -> dict[str, Any]:
        emit_activity_event("research", "node.enter", status="started", emit=emit)
        principal = extract_principal(state)
        if principal is None:
            emit_activity_event(
                "research",
                "node.exit",
                status="error",
                detail={"reason": "missing_principal"},
                emit=emit,
            )
            return {"errors": ["research: missing or invalid principal in state"]}

        if not has_permission(principal.role, Permission.RESEARCH):
            emit_activity_event(
                "research",
                "node.exit",
                status="blocked",
                detail={"role": principal.role.value, "reason": "authz_denied"},
                emit=emit,
            )
            return {
                "errors": [
                    f"research(authz_error): Role '{principal.role.value}' is not authorized "
                    "to run deep research."
                ]
            }

        query = str(state.get("query") or "").strip()
        if not query:
            messages = state.get("messages") or []
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
                    query = msg.content.strip()
                    break

        effective_today = _resolve_today(today, settings)
        budget = budget_factory() if budget_factory is not None else _make_budget(settings)

        try:
            await active_catalog.ensure_loaded()
            plan_code = await generate_search_plan(
                query,
                today=effective_today,
                batch_size=budget.batch_size,
                llm=planner_llm,
                emit=emit,
            )
            helpers = build_sandbox_helpers(
                active_catalog,
                principal,
                today=effective_today,
                default_batch_size=budget.batch_size,
            )
            sandbox_res = execute_sandboxed_plan(plan_code, helpers)
            tasks, group_by = _extract_tasks(sandbox_res.result)
        except CBError as exc:
            emit_activity_event(
                "research",
                "node.exit",
                status="error",
                detail={"error_code": exc.code},
                emit=emit,
            )
            return {"errors": [f"research({exc.code}): {exc.user_message}"]}
        except Exception as exc:
            emit_activity_event(
                "research",
                "node.exit",
                status="error",
                detail={"error_type": type(exc).__name__},
                emit=emit,
            )
            return {"errors": [f"research: failed to execute plan ({type(exc).__name__})"]}

        batch_model = (batch_llm if batch_llm is not None else get_chat_model("fast")).with_config(
            tags=[TAG_NOSTREAM]
        )

        all_findings: list[BatchFinding] = []
        failed_batches = 0
        failure_reasons: list[str] = []
        incomplete = False

        if tasks:
            try:
                async with asyncio.timeout(budget.timeout_seconds):
                    outcomes = await asyncio.gather(
                        *[
                            _run_batch_task(
                                task,
                                principal=principal,
                                catalog=active_catalog,
                                budget=budget,
                                batch_model=batch_model,
                                batch_system_prompt=batch_system_prompt,
                                emit=emit,
                            )
                            for task in tasks
                        ],
                        return_exceptions=True,
                    )
                for outcome in outcomes:
                    if isinstance(outcome, BaseException):
                        failed_batches += 1
                        incomplete = True
                        failure_reasons.append(str(outcome))
                    else:
                        sub_f, sub_failed, sub_reasons = outcome
                        all_findings.extend(sub_f)
                        if sub_failed:
                            failed_batches += sub_failed
                            incomplete = True
                            failure_reasons.extend(sub_reasons)
            except (TimeoutError, RLMBudgetExceeded) as exc:
                incomplete = True
                failed_batches += 1
                failure_reasons.append(str(exc) or "RLM timeout exceeded")

        emit_activity_event(
            "research",
            "rlm.aggregating",
            status="started",
            detail={"findings_count": len(all_findings), "group_by": group_by},
            emit=emit,
        )
        aggregated = aggregate_findings(
            all_findings,
            group_by=group_by,
            incomplete=incomplete,
            failed_batches=failed_batches,
            failure_reasons=failure_reasons,
        )
        evidence = _build_research_evidence(
            aggregated.findings,
            principal=principal,
            catalog=active_catalog,
        )

        emit_activity_event(
            "research",
            "rlm.aggregating",
            status="ok",
            detail={
                "total_documents": aggregated.total_documents,
                "groups": aggregated.root_cause_counts,
                "incomplete": aggregated.incomplete,
            },
            emit=emit,
        )
        emit_activity_event(
            "research",
            "node.exit",
            status="ok",
            detail={
                "total_documents": aggregated.total_documents,
                "incomplete": aggregated.incomplete,
            },
            emit=emit,
        )

        findings_payload = aggregated.model_dump(mode="json")
        findings_payload["plan"] = plan_code
        return {
            "findings": findings_payload,
            "evidence": evidence,
        }

    return research
