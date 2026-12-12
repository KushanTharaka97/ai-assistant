"""LangGraph agents package exposing state, activity events, and graph builder.

Task: T08  (see docs/todo/T08-*.md)
"""

from cb_assistant.agents.events import (
    ActivityEvent,
    ActivityStatus,
    EventEmitter,
    emit_activity_event,
)
from cb_assistant.agents.graph import GraphDependencies, build_graph
from cb_assistant.agents.state import (
    AgentState,
    Evidence,
    RouteOption,
    SupervisorPlan,
    ToolCallSpec,
    ValidationResult,
    append_errors,
    dedupe_evidence,
    extract_principal,
    principal_to_state,
)

__all__ = [
    "ActivityEvent",
    "ActivityStatus",
    "AgentState",
    "EventEmitter",
    "Evidence",
    "GraphDependencies",
    "RouteOption",
    "SupervisorPlan",
    "ToolCallSpec",
    "ValidationResult",
    "append_errors",
    "build_graph",
    "dedupe_evidence",
    "emit_activity_event",
    "extract_principal",
    "principal_to_state",
]
