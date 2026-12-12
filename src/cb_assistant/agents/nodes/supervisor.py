"""Node: supervisor — intent classification, decomposition, and routing.

Why: uses Gemini Flash with structured JSON output to choose the optimal route
(`retrieval | research | tool | direct`), namespaces, filters, and tools while
incorporating validator critique on bounded retry iterations.

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.constants import TAG_NOSTREAM

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.state import SupervisorPlan, extract_principal
from cb_assistant.domain import Principal
from cb_assistant.errors import CBError
from cb_assistant.llm.gemini import ainvoke_chat, get_chat_model
from cb_assistant.logging import get_logger
from cb_assistant.memory.short_term import trim_conversation_messages
from cb_assistant.tools.registry import ToolRegistry

_logger = get_logger(__name__)

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]

_PROMPT_PATH = Path(__file__).resolve().parents[2] / "llm" / "prompts" / "supervisor.md"
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_RESEARCH_RULE_RE = re.compile(
    r"(?i)(?:payments?\s+outage\s+trends?"
    r"|summari[sz]e\s+all\b"
    r"|\brecurring\b"
    r"|\boutage\s+trends?\b"
    r"|\bincident\s+trends?\b)"
)


def _load_supervisor_prompt() -> str:
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return (
            "Classify intent and return JSON with keys: "
            "intent, sub_tasks, route, namespaces, filters, needs_tools, alpha."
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


def _try_parse_plan_json(raw_text: str) -> SupervisorPlan | None:
    text = raw_text.strip()
    match = _JSON_BLOCK_RE.search(text)
    candidate = match.group(1) if match else text

    # Fallback: locate the outermost JSON object if extra prose surrounds it.
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, Mapping):
            return SupervisorPlan.model_validate(parsed)
    except Exception as exc:
        _logger.warning("supervisor.plan_json_invalid", error_type=type(exc).__name__)
    return None


def _parse_plan_json(raw_text: str, fallback_query: str) -> SupervisorPlan:
    parsed = _try_parse_plan_json(raw_text)
    if parsed is not None:
        return parsed
    return SupervisorPlan(
        intent=fallback_query[:120] or "knowledge_query",
        sub_tasks=[fallback_query] if fallback_query else [],
        route="retrieval",
    )


def _apply_routing_rules(plan: SupervisorPlan, query: str) -> SupervisorPlan:
    """Enforce deterministic routing rule: trend/all/recurring queries -> `research`."""
    if _RESEARCH_RULE_RE.search(query) and plan.route not in ("research", "tool"):
        return plan.model_copy(update={"route": "research"})
    if plan.route == "tool" and not plan.needs_tools:
        return plan.model_copy(update={"route": "retrieval"})
    return plan


def _summarize_prop_type(prop_schema: Mapping[str, Any]) -> str:
    """Render a compact JSON-schema type label (handling Pydantic `anyOf` optionals)."""
    if "type" in prop_schema:
        return str(prop_schema["type"])
    any_of = prop_schema.get("anyOf")
    if isinstance(any_of, list):
        types = [
            str(entry["type"])
            for entry in any_of
            if isinstance(entry, Mapping) and entry.get("type") not in (None, "null")
        ]
        if types:
            return " | ".join(types)
    return "any"


def _format_tool_catalog(
    tool_registry: ToolRegistry | None,
    available_tools: Sequence[str],
    principal: Principal | None,
) -> str:
    """Format role-visible tools with their exact argument schemas for the Supervisor prompt."""
    if tool_registry is not None:
        tools = (
            tool_registry.list_for_principal(principal)
            if principal is not None
            else tool_registry.list_all()
        )
        if not tools:
            return "(none)"
        lines: list[str] = []
        for tool in tools:
            schema = tool.args_schema.model_json_schema()
            required = set(schema.get("required") or [])
            props = schema.get("properties") or {}
            arg_spec = {
                prop_name: (
                    f"{_summarize_prop_type(prop_def)} "
                    f"({'required' if prop_name in required else 'optional'})"
                )
                for prop_name, prop_def in props.items()
                if isinstance(prop_def, Mapping)
            }
            lines.append(
                f"- {tool.name}: {tool.description} "
                f"| args: {json.dumps(arg_spec, ensure_ascii=True)}"
            )
        return "\n".join(lines)
    return ", ".join(available_tools) if available_tools else "(none)"


def make_supervisor_node(
    llm: Runnable[Any, BaseMessage] | None = None,
    *,
    available_tools: Sequence[str] = (),
    tool_registry: ToolRegistry | None = None,
    timeout_seconds: float = 15.0,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `supervisor` LangGraph node."""
    system_prompt = _load_supervisor_prompt()

    async def supervisor(state: Mapping[str, Any]) -> dict[str, Any]:
        retries = int(state.get("retries", 0) or 0)
        emit_activity_event(
            "supervisor",
            "node.enter",
            status="started",
            detail={"retries": retries},
            emit=emit,
        )

        # Context isolation: read only query, trimmed history, summary, user_context, critique.
        query = str(state.get("query") or "").strip()
        messages = state.get("messages") or []
        if not query and isinstance(messages, Sequence):
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
                    query = msg.content.strip()
                    break

        principal = extract_principal(state)
        summary = str(state.get("summary") or "").strip()
        validation = state.get("validation")
        critique = ""
        if isinstance(validation, Mapping):
            critique = str(validation.get("critique") or "").strip()

        recent = trim_conversation_messages(
            [m for m in messages if isinstance(m, BaseMessage)],
            max_tokens=800,
            include_system=False,
        )
        history_lines = [
            f"{getattr(m, 'type', 'msg').upper()}: {_message_text(m)[:300]}"
            for m in recent[:-1]
        ]

        tools_section = _format_tool_catalog(tool_registry, available_tools, principal)
        user_sections = [
            f"User role (informational only): {principal.role.value if principal else 'unknown'}",
            f"Available tools:\n{tools_section}",
        ]
        if summary:
            user_sections.append(f"<session_summary>\n{summary}\n</session_summary>")
        if history_lines:
            user_sections.append(
                "<recent_turns>\n" + "\n".join(history_lines) + "\n</recent_turns>"
            )
        if critique:
            user_sections.append(
                f"<validator_critique retry=\"{retries}\">\n{critique}\n</validator_critique>"
            )
        user_sections.append(f"<user_query>\n{query}\n</user_query>")

        prompt_messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content="\n\n".join(user_sections)),
        ]

        model = llm if llm is not None else get_chat_model("fast")
        # Tag with TAG_NOSTREAM so internal routing JSON never leaks into token stream.
        silent_model = model.with_config(tags=[TAG_NOSTREAM])

        try:
            response = await ainvoke_chat(
                silent_model,
                prompt_messages,
                timeout_seconds=timeout_seconds,
            )
            parsed_plan = _try_parse_plan_json(_message_text(response))
            if parsed_plan is None:
                # 1 repair retry on malformed structured output before defaulting to retrieval.
                repair_messages = [
                    *prompt_messages,
                    response,
                    HumanMessage(
                        content=(
                            "Your previous reply was not valid JSON matching the SupervisorPlan "
                            "schema. Reply ONLY with valid JSON containing keys: "
                            "intent, sub_tasks, route, namespaces, filters, needs_tools, alpha."
                        )
                    ),
                ]
                repair_resp = await ainvoke_chat(
                    silent_model,
                    repair_messages,
                    timeout_seconds=timeout_seconds,
                )
                parsed_plan = _parse_plan_json(_message_text(repair_resp), query)
            plan = _apply_routing_rules(parsed_plan, query)
        except CBError as exc:
            fallback = _apply_routing_rules(
                SupervisorPlan(
                    intent=query[:120] or "knowledge_query",
                    sub_tasks=[query] if query else [],
                    route="retrieval",
                ),
                query,
            )
            emit_activity_event(
                "supervisor",
                "node.exit",
                status="error",
                detail={"error_code": exc.code, "fallback_route": fallback.route},
                emit=emit,
            )
            return {
                "plan": fallback.model_dump(mode="json"),
                "route": fallback.route,
                "errors": [f"supervisor({exc.code}): {exc.user_message}"],
            }
        except Exception as exc:
            fallback = _apply_routing_rules(
                SupervisorPlan(
                    intent=query[:120] or "knowledge_query",
                    sub_tasks=[query] if query else [],
                    route="retrieval",
                ),
                query,
            )
            emit_activity_event(
                "supervisor",
                "node.exit",
                status="error",
                detail={"error_type": type(exc).__name__, "fallback_route": fallback.route},
                emit=emit,
            )
            return {
                "plan": fallback.model_dump(mode="json"),
                "route": fallback.route,
                "errors": [f"supervisor: planning failed ({type(exc).__name__})"],
            }

        emit_activity_event(
            "supervisor",
            "node.exit",
            status="ok",
            detail={
                "route": plan.route,
                "intent": plan.intent,
                "namespaces": [ns.value for ns in plan.namespaces],
                "tools": [t.name for t in plan.needs_tools],
            },
            emit=emit,
        )
        return {
            "plan": plan.model_dump(mode="json"),
            "route": plan.route,
        }

    return supervisor
