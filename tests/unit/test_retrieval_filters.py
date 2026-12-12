"""Unit tests for server-side RBAC Pinecone metadata filter construction."""

from __future__ import annotations

from datetime import date

import pytest

from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal, Role
from cb_assistant.errors import InvalidRequest
from cb_assistant.retrieval.filters import allowed_access_levels, build_metadata_filter
from cb_assistant.retrieval.models import date_to_unix_ts


def _principal(role: Role, department: Department = Department.PAYMENTS) -> Principal:
    return Principal(user_id=f"u-{role.value}", role=role, department=department)


def test_allowed_access_levels_by_role() -> None:
    assert allowed_access_levels(_principal(Role.VIEWER)) == [
        AccessLevel.PUBLIC,
        AccessLevel.INTERNAL,
    ]
    assert allowed_access_levels(_principal(Role.ANALYST)) == [
        AccessLevel.PUBLIC,
        AccessLevel.INTERNAL,
        AccessLevel.CONFIDENTIAL,
    ]
    assert allowed_access_levels(_principal(Role.ADMIN)) == [
        AccessLevel.PUBLIC,
        AccessLevel.INTERNAL,
        AccessLevel.CONFIDENTIAL,
        AccessLevel.RESTRICTED,
    ]


def test_viewer_filter_never_includes_confidential_or_restricted() -> None:
    flt = build_metadata_filter(_principal(Role.VIEWER))
    assert flt == {"access_level": {"$in": ["public", "internal"]}}
    assert "confidential" not in flt["access_level"]["$in"]
    assert "restricted" not in flt["access_level"]["$in"]


def test_caller_filters_are_intersected_with_rbac_clause() -> None:
    start = date(2026, 7, 1)
    end = date(2026, 9, 30)
    flt = build_metadata_filter(
        _principal(Role.ANALYST),
        departments=[Department.PAYMENTS, "cards"],
        document_types=[DocumentType.INCIDENT],
        created_after=start,
        created_before=end,
        tags=["kafka", "idempotency"],
    )

    assert "$and" in flt
    clauses = flt["$and"]
    assert clauses[0] == {"access_level": {"$in": ["public", "internal", "confidential"]}}
    assert {"department": {"$in": ["payments", "cards"]}} in clauses
    assert {"document_type": {"$in": ["incident"]}} in clauses
    assert {
        "created_ts": {"$gte": date_to_unix_ts(start), "$lte": date_to_unix_ts(end)}
    } in clauses
    assert {"tags": {"$in": ["kafka", "idempotency"]}} in clauses


def test_llm_caller_filter_cannot_override_or_widen_rbac() -> None:
    malicious_filter = {
        "access_level": {"$in": ["public", "internal", "confidential", "restricted"]},
        "$or": [
            {"access_level": "restricted"},
            {"severity": "SEV1"},
        ],
    }
    flt = build_metadata_filter(_principal(Role.VIEWER), caller_filter=malicious_filter)

    assert "$and" in flt
    rbac_clause, caller_clause = flt["$and"]
    assert rbac_clause == {"access_level": {"$in": ["public", "internal"]}}
    assert "access_level" not in caller_clause
    assert caller_clause == {"$or": [{"severity": "SEV1"}]}


def test_caller_filter_with_only_access_level_is_dropped() -> None:
    flt = build_metadata_filter(
        _principal(Role.VIEWER),
        caller_filter={"access_level": {"$eq": "restricted"}},
    )
    assert flt == {"access_level": {"$in": ["public", "internal"]}}


def test_invalid_date_range_raises_invalid_request() -> None:
    with pytest.raises(InvalidRequest, match="created_after"):
        build_metadata_filter(
            _principal(Role.ANALYST),
            created_after=date(2026, 10, 1),
            created_before=date(2026, 9, 1),
        )


def test_invalid_department_raises_invalid_request() -> None:
    with pytest.raises(InvalidRequest, match="department"):
        build_metadata_filter(_principal(Role.VIEWER), departments=["nonexistent_dept"])
