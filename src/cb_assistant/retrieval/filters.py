"""Build Pinecone metadata filter from Principal (RBAC) + caller filters.

Why: authorization for vector retrieval must be enforced server-side from the verified
JWT `Principal`. Optional caller or LLM-provided filters (department, document_type,
date range, tags, or raw filter dicts) are strictly intersected with the RBAC clause via
`$and` and stripped of any `access_level` key so a caller can never widen clearance.

Task: T04  (see docs/todo/T04-*.md)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from cb_assistant.auth.rbac import max_access_level
from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal
from cb_assistant.errors import InvalidRequest
from cb_assistant.retrieval.models import date_to_unix_ts

_FORBIDDEN_CALLER_KEYS = frozenset({"access_level"})


def allowed_access_levels(principal: Principal) -> list[AccessLevel]:
    """Return all document `AccessLevel`s the verified `principal` is permitted to read."""
    return AccessLevel.up_to(max_access_level(principal.role))


def _normalize_enum_values(
    values: Sequence[Department | DocumentType | str],
    enum_cls: type[Department] | type[DocumentType],
    field_name: str,
) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in values:
        try:
            item = raw if isinstance(raw, enum_cls) else enum_cls(str(raw).strip().lower())
        except ValueError as exc:
            raise InvalidRequest(f"Invalid {field_name} filter value: {raw!r}") from exc
        if item.value not in seen:
            seen.add(item.value)
            normalized.append(item.value)
    return normalized


def _to_unix_ts(value: date | int) -> int:
    if isinstance(value, bool):
        raise InvalidRequest("Date range filter cannot be a boolean.")
    if isinstance(value, int):
        return value
    return date_to_unix_ts(value)


def _sanitize_caller_filter(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    """Recursively strip any `access_level` clause from an untrusted caller/LLM filter."""
    cleaned: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _FORBIDDEN_CALLER_KEYS:
            continue
        if key in ("$and", "$or") and isinstance(value, list):
            nested_items = [
                sanitized
                for item in value
                if isinstance(item, Mapping)
                and (sanitized := _sanitize_caller_filter(item)) is not None
            ]
            if nested_items:
                cleaned[key] = nested_items
        elif isinstance(value, Mapping):
            sanitized = _sanitize_caller_filter(value)
            if sanitized is not None:
                cleaned[key] = sanitized
        else:
            cleaned[key] = value
    return cleaned or None


def build_metadata_filter(
    principal: Principal,
    *,
    departments: Sequence[Department | str] | None = None,
    document_types: Sequence[DocumentType | str] | None = None,
    created_after: date | int | None = None,
    created_before: date | int | None = None,
    tags: Sequence[str] | None = None,
    caller_filter: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Pinecone metadata filter that ALWAYS enforces the principal's RBAC ceiling.

    Caller-supplied filters are intersected with the RBAC clause via `$and` and can never
    widen or replace `access_level`.
    """
    allowed = [level.value for level in allowed_access_levels(principal)]
    rbac_clause: dict[str, Any] = {"access_level": {"$in": allowed}}

    clauses: list[dict[str, Any]] = []

    if departments:
        dept_values = _normalize_enum_values(departments, Department, "department")
        clauses.append({"department": {"$in": dept_values}})

    if document_types:
        doc_type_values = _normalize_enum_values(document_types, DocumentType, "document_type")
        clauses.append({"document_type": {"$in": doc_type_values}})

    if created_after is not None or created_before is not None:
        range_clause: dict[str, int] = {}
        if created_after is not None:
            range_clause["$gte"] = _to_unix_ts(created_after)
        if created_before is not None:
            range_clause["$lte"] = _to_unix_ts(created_before)
        if "$gte" in range_clause and "$lte" in range_clause:
            if range_clause["$gte"] > range_clause["$lte"]:
                raise InvalidRequest("created_after must be on or before created_before.")
        clauses.append({"created_ts": range_clause})

    if tags:
        clean_tags = list(dict.fromkeys(t.strip() for t in tags if t and t.strip()))
        if clean_tags:
            clauses.append({"tags": {"$in": clean_tags}})

    if caller_filter:
        sanitized = _sanitize_caller_filter(caller_filter)
        if sanitized:
            clauses.append(sanitized)

    if not clauses:
        return rbac_clause

    return {"$and": [rbac_clause, *clauses]}
