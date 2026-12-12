"""Unit tests for AgentState reducers, boundary models, and ActivityEvent emitter."""

from __future__ import annotations

from typing import Any

from cb_assistant.agents.events import ActivityEvent, emit_activity_event
from cb_assistant.agents.state import (
    Evidence,
    SupervisorPlan,
    ValidationResult,
    append_errors,
    dedupe_evidence,
    extract_principal,
    principal_to_state,
)
from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal, Role


def test_activity_event_shape_and_emitter() -> None:
    emitted: list[dict[str, Any]] = []
    payload = emit_activity_event(
        "supervisor",
        "node.enter",
        status="started",
        detail={"turn": 1},
        emit=emitted.append,
    )
    assert set(payload.keys()) == {"ts", "node", "kind", "status", "detail"}
    assert emitted == [payload]
    assert ActivityEvent.model_validate(payload).node == "supervisor"

    # Calling outside a LangGraph run without a custom emitter safely no-ops
    no_op_payload = emit_activity_event("retrieval", "retrieval.completed", detail={"hits": 3})
    assert no_op_payload["kind"] == "retrieval.completed"


def test_dedupe_evidence_reducer_keeps_higher_score_and_resets_on_none() -> None:
    e1 = Evidence(id="c1", doc_id="POL-01", text="v1", score=0.4).model_dump(mode="json")
    e2 = Evidence(id="c2", doc_id="POL-02", text="v2", score=0.8).model_dump(mode="json")
    e1_better = Evidence(id="c1", doc_id="POL-01", text="v1-reranked", score=0.95).model_dump(
        mode="json"
    )

    merged = dedupe_evidence([e1, e2], [e1_better])
    assert [m["id"] for m in merged] == ["c1", "c2"]
    assert merged[0]["score"] == 0.95
    assert merged[0]["text"] == "v1-reranked"
    assert dedupe_evidence(merged, None) == []


def test_append_errors_reducer() -> None:
    assert append_errors(["e1"], ["e2", ""]) == ["e1", "e2"]
    assert append_errors(["e1"], None) == []


def test_supervisor_plan_coerces_namespaces_and_tools() -> None:
    plan = SupervisorPlan.model_validate(
        {
            "intent": "Find incident history",
            "sub_tasks": ["check incidents"],
            "route": "tool",
            "namespaces": ["incident", "INVALID_NS", "policy"],
            "needs_tools": [
                "mcp_incident_records",
                {"name": "mcp_service_catalog", "args": {"name": "cards"}},
            ],
            "alpha": 0.7,
        }
    )
    assert plan.namespaces == [DocumentType.INCIDENT, DocumentType.POLICY]
    assert [t.name for t in plan.needs_tools] == ["mcp_incident_records", "mcp_service_catalog"]
    assert plan.needs_tools[1].args == {"name": "cards"}


def test_principal_roundtrip_and_validation_result() -> None:
    p = Principal(user_id="u1", role=Role.ANALYST, department=Department.PAYMENTS)
    state_dict = principal_to_state(p)
    assert isinstance(state_dict, dict)
    assert extract_principal({"principal": state_dict}) == p
    assert extract_principal({"principal": p}) == p
    assert extract_principal({"principal": "bad"}) is None

    val = ValidationResult(
        passed=False,
        reasons=["Missing citation"],
        critique="Add citations",
        invalid_doc_ids=["FAKE-1"],
    )
    assert val.passed is False
    assert AccessLevel.INTERNAL < AccessLevel.CONFIDENTIAL
