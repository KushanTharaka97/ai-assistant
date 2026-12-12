"""Build and compile the main CB-Assist LangGraph `StateGraph`.

Why: wires security guards, memory nodes, supervisor routing, retrieval/tool/research
workers, bounded validation retries (`retries <= 2`), HITL gating, failure handling,
and response generation into a single checkpointable graph.

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.nodes.human_approval import make_human_approval_node
from cb_assistant.agents.nodes.input_guard import make_input_guard_node
from cb_assistant.agents.nodes.load_memory import make_load_memory_node
from cb_assistant.agents.nodes.memory_update import make_memory_update_node
from cb_assistant.agents.nodes.response import make_response_node
from cb_assistant.agents.nodes.retrieval import make_retrieval_node
from cb_assistant.agents.nodes.supervisor import make_supervisor_node
from cb_assistant.agents.nodes.tool_executor import make_tool_executor_node
from cb_assistant.agents.nodes.validator import MAX_VALIDATION_RETRIES, make_validator_node
from cb_assistant.agents.state import AgentState
from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.security.input_guard import InputGuard
from cb_assistant.security.output_guard import OutputGuard
from cb_assistant.tools.gateway import ToolGateway

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]


@dataclass
class GraphDependencies:
    """Injected runtime dependencies and optional T09/T10/T14 node hooks for `build_graph`."""

    gateway: ToolGateway
    memory_store: LongTermMemoryStore
    supervisor_llm: Runnable[Any, BaseMessage] | None = None
    response_llm: Runnable[Any, BaseMessage] | None = None
    summarizer_llm: Runnable[Any, BaseMessage] | None = None
    input_guard: InputGuard | None = None
    output_guard: OutputGuard | None = None
    max_validation_retries: int = MAX_VALIDATION_RETRIES
    emit: EventEmitter | None = None
    research_node: NodeCallable | None = None
    human_approval_node: NodeCallable | None = None
    failure_handler_node: NodeCallable | None = None


def _make_default_research_node(emit: EventEmitter | None = None) -> NodeCallable:
    """Placeholder research hook until T09 (RLM research agent) is plugged in."""

    async def research(state: Mapping[str, Any]) -> dict[str, Any]:
        emit_activity_event("research", "node.enter", status="started", emit=emit)
        emit_activity_event(
            "research",
            "node.exit",
            status="skipped",
            detail={"reason": "rlm_not_configured"},
            emit=emit,
        )
        return {
            "findings": {
                "incomplete": True,
                "summary": (
                    "Deep multi-document research (RLM) is not configured in this build; "
                    "please narrow the question for standard retrieval."
                ),
            }
        }

    return research


def _make_default_human_approval_node(emit: EventEmitter | None = None) -> NodeCallable:
    """Fail-closed placeholder HITL hook until T10 (`interrupt`) is plugged in.

    Security rule: NEVER auto-approve high-risk tools; always cancel/refuse.
    """

    async def human_approval(state: Mapping[str, Any]) -> dict[str, Any]:
        emit_activity_event("human_approval", "node.enter", status="started", emit=emit)
        pending = state.get("pending_hitl")
        tool_name = (
            str(pending.get("tool_name") or "high-risk tool")
            if isinstance(pending, Mapping)
            else "high-risk tool"
        )
        refusal = (
            f"Action cancelled: '{tool_name}' requires explicit administrator "
            "human-in-the-loop approval before execution."
        )
        emit_activity_event(
            "human_approval",
            "hitl.denied",
            status="blocked",
            detail={"tool": tool_name, "reason": "fail_closed_default"},
            emit=emit,
        )
        emit_activity_event("human_approval", "node.exit", status="blocked", emit=emit)
        return {
            "pending_hitl": None,
            "hitl_approved": False,
            "blocked": True,
            "block_message": refusal,
            "errors": [f"human_approval: cancelled '{tool_name}' (fail-closed)"],
        }

    return human_approval


def _make_default_failure_handler_node(emit: EventEmitter | None = None) -> NodeCallable:
    """Graceful degradation placeholder until T14 failure handler is plugged in."""

    async def failure_handler(state: Mapping[str, Any]) -> dict[str, Any]:
        errors = list(state.get("errors") or [])
        emit_activity_event(
            "failure_handler",
            "node.enter",
            status="error",
            detail={"error_count": len(errors)},
            emit=emit,
        )
        emit_activity_event("failure_handler", "node.exit", status="ok", emit=emit)
        return {}

    return failure_handler


def _route_after_input_guard(state: AgentState) -> str:
    return "response" if state.get("blocked") else "load_memory"


def _route_after_supervisor(state: AgentState) -> str:
    route = state.get("route", "retrieval")
    if route == "direct":
        return "response"
    if route == "tool":
        return "tool_executor"
    if route == "research":
        return "research"
    return "retrieval"


def _route_after_worker(state: AgentState) -> str:
    if state.get("errors") and not state.get("evidence") and not state.get("findings"):
        return "failure_handler"
    return "validator"


def _route_after_tool_executor(state: AgentState) -> str:
    if state.get("pending_hitl"):
        return "human_approval"
    if state.get("errors") and not state.get("tool_results"):
        return "failure_handler"
    return "validator"


def _route_after_human_approval(state: AgentState) -> str:
    if state.get("hitl_approved") and state.get("pending_hitl"):
        return "tool_executor"
    return "response"


def _route_after_validator(state: AgentState) -> str:
    validation = state.get("validation") or {}
    if validation.get("passed"):
        return "response"
    if validation.get("degraded"):
        return "response"
    return "supervisor"


def build_graph(
    deps: GraphDependencies,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Assemble and compile the main CB-Assist `StateGraph`."""
    available_tools = deps.gateway.registry.names()

    builder: StateGraph[Any] = StateGraph(AgentState)

    builder.add_node("input_guard", make_input_guard_node(deps.input_guard, emit=deps.emit))
    builder.add_node("load_memory", make_load_memory_node(deps.memory_store, emit=deps.emit))
    builder.add_node(
        "supervisor",
        make_supervisor_node(
            llm=deps.supervisor_llm,
            available_tools=available_tools,
            emit=deps.emit,
        ),
    )
    builder.add_node("retrieval", make_retrieval_node(deps.gateway, emit=deps.emit))
    builder.add_node(
        "research",
        deps.research_node or _make_default_research_node(emit=deps.emit),
    )
    builder.add_node("tool_executor", make_tool_executor_node(deps.gateway, emit=deps.emit))
    default_hitl_node = (
        make_human_approval_node(audit_logger=deps.gateway.audit_logger, emit=deps.emit)
        if checkpointer is not None
        else _make_default_human_approval_node(emit=deps.emit)
    )
    builder.add_node(
        "human_approval",
        deps.human_approval_node or default_hitl_node,
    )
    builder.add_node(
        "validator",
        make_validator_node(max_retries=deps.max_validation_retries, emit=deps.emit),
    )
    builder.add_node(
        "failure_handler",
        deps.failure_handler_node or _make_default_failure_handler_node(emit=deps.emit),
    )
    builder.add_node(
        "response",
        make_response_node(
            llm=deps.response_llm,
            output_guard=deps.output_guard,
            emit=deps.emit,
        ),
    )
    builder.add_node(
        "memory_update",
        make_memory_update_node(
            deps.memory_store,
            summarizer_llm=deps.summarizer_llm,
            emit=deps.emit,
        ),
    )

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard",
        _route_after_input_guard,
        {"response": "response", "load_memory": "load_memory"},
    )
    builder.add_edge("load_memory", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_after_supervisor,
        {
            "retrieval": "retrieval",
            "research": "research",
            "tool_executor": "tool_executor",
            "response": "response",
        },
    )
    builder.add_conditional_edges(
        "retrieval",
        _route_after_worker,
        {"validator": "validator", "failure_handler": "failure_handler"},
    )
    builder.add_conditional_edges(
        "research",
        _route_after_worker,
        {"validator": "validator", "failure_handler": "failure_handler"},
    )
    builder.add_conditional_edges(
        "tool_executor",
        _route_after_tool_executor,
        {
            "human_approval": "human_approval",
            "validator": "validator",
            "failure_handler": "failure_handler",
        },
    )
    builder.add_conditional_edges(
        "human_approval",
        _route_after_human_approval,
        {"tool_executor": "tool_executor", "response": "response"},
    )
    builder.add_edge("failure_handler", "response")
    builder.add_conditional_edges(
        "validator",
        _route_after_validator,
        {"response": "response", "supervisor": "supervisor"},
    )
    builder.add_edge("response", "memory_update")
    builder.add_edge("memory_update", END)

    return builder.compile(checkpointer=checkpointer)
