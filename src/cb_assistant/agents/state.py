"""AgentState TypedDict, boundary Pydantic models, and state reducers.

Why: defines the single shared state schema for the main LangGraph `StateGraph`
with JSON-safe dict payloads (avoiding unregistered msgpack warnings in
`AsyncSqliteSaver`) and deterministic reducers for evidence deduplication and
append-only error collection.

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, field_validator

from cb_assistant.domain import AccessLevel, DocumentType, Principal

RouteOption = Literal["retrieval", "research", "tool", "direct"]
EvidenceSource = Literal["retrieval", "tool", "research"]


class ToolCallSpec(BaseModel):
    """Structured tool invocation requested by the supervisor."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)


class SupervisorPlan(BaseModel):
    """Structured routing and decomposition plan produced by the supervisor node."""

    model_config = ConfigDict(frozen=True)

    intent: str = Field(min_length=1)
    sub_tasks: list[str] = Field(default_factory=list)
    route: RouteOption = "retrieval"
    namespaces: list[DocumentType] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)
    needs_tools: list[ToolCallSpec] = Field(default_factory=list)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("namespaces", mode="before")
    @classmethod
    def _coerce_namespaces(cls, value: object) -> list[DocumentType]:
        if not value or not isinstance(value, (list, tuple)):
            return []
        result: list[DocumentType] = []
        for item in value:
            if isinstance(item, DocumentType):
                result.append(item)
            elif isinstance(item, str):
                try:
                    result.append(DocumentType(item.strip().lower()))
                except ValueError:
                    continue
        return list(dict.fromkeys(result))

    @field_validator("needs_tools", mode="before")
    @classmethod
    def _coerce_needs_tools(cls, value: object) -> list[ToolCallSpec]:
        if not value or not isinstance(value, (list, tuple)):
            return []
        specs: list[ToolCallSpec] = []
        for item in value:
            if isinstance(item, ToolCallSpec):
                specs.append(item)
            elif isinstance(item, str) and item.strip():
                specs.append(ToolCallSpec(name=item.strip().lower()))
            elif isinstance(item, Mapping) and item.get("name"):
                specs.append(
                    ToolCallSpec(
                        name=str(item["name"]).strip().lower(),
                        args=dict(item.get("args") or {}),
                    )
                )
        return specs


class Evidence(BaseModel):
    """Normalized evidence unit collected by retrieval, research, or tools."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    title: str = ""
    section: str = ""
    text: str = ""
    source: EvidenceSource = "retrieval"
    access_level: AccessLevel = AccessLevel.PUBLIC
    document_type: DocumentType | None = None
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ValidationResult(BaseModel):
    """Structured verdict emitted by the validator node."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    reasons: list[str] = Field(default_factory=list)
    critique: str = ""
    unauthorized_doc_ids: list[str] = Field(default_factory=list)
    invalid_doc_ids: list[str] = Field(default_factory=list)
    degraded: bool = False


def dedupe_evidence(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Reducer that merges evidence dicts while deduplicating by `id`.

    Passing `None` as `right` explicitly resets the evidence list at turn start.
    """
    if right is None:
        return []
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for item in [*(left or []), *right]:
        if not isinstance(item, Mapping):
            continue
        item_dict = dict(item)
        key = str(
            item_dict.get("id")
            or f"{item_dict.get('doc_id', '')}:{item_dict.get('section', '')}"
        )
        if key not in merged:
            order.append(key)
            merged[key] = item_dict
        else:
            existing_score = float(merged[key].get("score", 0.0) or 0.0)
            new_score = float(item_dict.get("score", 0.0) or 0.0)
            if new_score >= existing_score:
                merged[key] = item_dict

    return [merged[k] for k in order]


def append_errors(
    left: list[str] | None,
    right: list[str] | None,
) -> list[str]:
    """Append-only error reducer; passing `None` resets errors at turn start."""
    if right is None:
        return []
    return [*(left or []), *[str(err) for err in right if str(err).strip()]]


def extract_principal(state: Mapping[str, Any]) -> Principal | None:
    """Validate and return the immutable JWT `Principal` from `state`."""
    raw = state.get("principal")
    if isinstance(raw, Principal):
        return raw
    if isinstance(raw, Mapping):
        try:
            return Principal.model_validate(raw)
        except Exception:
            return None
    return None


def principal_to_state(principal: Principal) -> dict[str, Any]:
    """Serialize `Principal` to a JSON-safe dict for `AgentState` initialization."""
    return principal.model_dump(mode="json")


class AgentState(TypedDict, total=False):
    """Main LangGraph state schema (JSON-safe dicts + LangChain `BaseMessage`s).

    Note: `events` are intentionally excluded from state and streamed via
    `get_stream_writer()`. `principal` is set only by the API/caller layer and
    never returned in any node's state delta.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    principal: dict[str, Any]
    query: str
    blocked: bool
    block_message: str
    summary: str
    user_context: dict[str, Any] | None
    past_interactions: list[dict[str, Any]]
    plan: dict[str, Any]
    route: RouteOption
    evidence: Annotated[list[dict[str, Any]], dedupe_evidence]
    tool_results: list[dict[str, Any]]
    pending_hitl: dict[str, Any] | None
    hitl_approved: bool
    findings: dict[str, Any] | None
    validation: dict[str, Any]
    errors: Annotated[list[str], append_errors]
    retries: int
    citations: list[dict[str, Any]]
    content_access_level: str
    final_answer: str
