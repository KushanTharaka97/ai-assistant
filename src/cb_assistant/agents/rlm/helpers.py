"""RBAC-enforced document catalog and pure-sync sandbox helpers for RLM plans.

Why: RLM plans explore document collections using metadata-only listings (`list_docs`)
and targeted section fetches (`get_sections`), while deferring LLM sub-agent calls
(`sub_agent`) and aggregation (`aggregate`) as pure data descriptors so the AST sandbox
stays 100% synchronous and side-effect-free.

Task: T09  (see docs/todo/T09-*.md)
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import frontmatter

from cb_assistant.auth.rbac import Permission, has_permission, max_access_level
from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal
from cb_assistant.errors import AuthzError
from cb_assistant.security.content_sanitizer import sanitize_untrusted_text, spotlight_document

DEFAULT_DOCUMENTS_DIR = Path(__file__).resolve().parents[4] / "data" / "documents"
DEFAULT_SECTIONS = ("Summary", "Impact", "Root Cause", "Resolution")

_HEADING_RE = re.compile(r"^#{1,3}\s+(.+?)\s*$")
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class DocMeta:
    """Metadata-only document handle exposed to sandboxed RLM plans."""

    id: str
    doc_id: str
    title: str
    department: str
    document_type: str
    access_level: AccessLevel
    created_date: date
    severity: str | None
    tags: tuple[str, ...]
    sections: tuple[str, ...]


@dataclass(frozen=True)
class _IndexedDoc:
    meta: DocMeta
    sections: dict[str, str]
    body: str


@dataclass(frozen=True)
class SubAgentTask:
    """Deferred batch-analysis descriptor returned by `sub_agent(...)` in the sandbox."""

    task: str
    doc_ids: tuple[str, ...]
    depth: int = 1
    sections: tuple[str, ...] = DEFAULT_SECTIONS


@dataclass(frozen=True)
class AggregateRequest:
    """Deferred aggregation descriptor returned by `aggregate(...)` in the sandbox."""

    tasks: tuple[SubAgentTask, ...]
    group_by: str = "root_cause_category"


def _subtract_months(ref: date, months: int) -> date:
    year = ref.year
    month = ref.month - months
    while month <= 0:
        month += 12
        year -= 1
    # Clamp day to valid end-of-month (handles Feb 29 -> Feb 28).
    day = min(ref.day, 28) if month == 2 else min(ref.day, 30 if month in (4, 6, 9, 11) else 31)
    return date(year, month, day)


def resolve_date_expr(value: str | date | None, *, today: date) -> date | None:
    """Resolve ISO dates or relative expressions (`last_12_months`, `last_year`) via `today`."""
    if value is None:
        return None
    if isinstance(value, date):
        return value

    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    if not normalized:
        return None
    if normalized in ("last_12_months", "last_year", "past_year", "past_12_months"):
        return _subtract_months(today, 12)
    if normalized in ("last_6_months", "past_6_months"):
        return _subtract_months(today, 6)
    if normalized in ("last_90_days", "past_90_days"):
        return today - timedelta(days=90)
    if normalized in ("last_30_days", "past_30_days"):
        return today - timedelta(days=30)
    if normalized == "last_365_days":
        return today - timedelta(days=365)

    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _parse_markdown_sections(body: str) -> dict[str, str]:
    """Split a markdown body by headings into `{heading_name: section_text}`."""
    sections: dict[str, list[str]] = {}
    current_heading = "Body"
    sections[current_heading] = []

    for line in body.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            current_heading = match.group(1).strip()
            sections.setdefault(current_heading, [])
        else:
            sections.setdefault(current_heading, []).append(line)

    return {
        heading: "\n".join(lines).strip()
        for heading, lines in sections.items()
        if "\n".join(lines).strip()
    }


def _coerce_date(raw: Any) -> date:
    if isinstance(raw, date):
        return raw
    return date.fromisoformat(str(raw).strip())


class DocumentCatalog:
    """In-memory RBAC-enforced catalog over canonical markdown files in `data/documents/`."""

    def __init__(self, docs_dir: Path | str | None = None) -> None:
        self._docs_dir = Path(docs_dir) if docs_dir is not None else DEFAULT_DOCUMENTS_DIR
        self._docs: dict[str, _IndexedDoc] | None = None

    def _load_sync(self) -> dict[str, _IndexedDoc]:
        indexed: dict[str, _IndexedDoc] = {}
        if not self._docs_dir.exists():
            return indexed

        for md_path in sorted(self._docs_dir.rglob("*.md")):
            post = frontmatter.load(md_path)
            meta_dict = post.metadata or {}
            doc_id = str(meta_dict.get("doc_id") or md_path.stem).strip()
            title = str(meta_dict.get("title") or doc_id).strip()
            department = str(meta_dict.get("department") or "").strip().lower()
            document_type = str(meta_dict.get("document_type") or "").strip().lower()
            raw_access = str(meta_dict.get("access_level") or AccessLevel.RESTRICTED.value).lower()
            try:
                access_level = AccessLevel(raw_access)
            except ValueError:
                access_level = AccessLevel.RESTRICTED

            created_date = _coerce_date(meta_dict.get("created_date") or "1970-01-01")
            severity = str(meta_dict["severity"]).strip() if meta_dict.get("severity") else None
            raw_tags = meta_dict.get("tags") or []
            tags = tuple(str(t).strip().lower() for t in raw_tags if str(t).strip())

            sections = _parse_markdown_sections(post.content or "")
            meta = DocMeta(
                id=doc_id,
                doc_id=doc_id,
                title=title,
                department=department,
                document_type=document_type,
                access_level=access_level,
                created_date=created_date,
                severity=severity,
                tags=tags,
                sections=tuple(sections.keys()),
            )
            indexed[doc_id] = _IndexedDoc(meta=meta, sections=sections, body=post.content or "")
        return indexed

    async def ensure_loaded(self) -> None:
        """Load the document catalog off the event loop once and cache it."""
        if self._docs is None:
            self._docs = await asyncio.to_thread(self._load_sync)

    def _require_loaded(self) -> dict[str, _IndexedDoc]:
        if self._docs is None:
            self._docs = self._load_sync()
        return self._docs

    def _check_research_permission(self, principal: Principal) -> AccessLevel:
        if not has_permission(principal.role, Permission.RESEARCH):
            raise AuthzError(
                f"Role '{principal.role.value}' is not authorized to run RLM research."
            )
        return max_access_level(principal.role)

    def list_docs(
        self,
        principal: Principal,
        *,
        document_type: DocumentType | str | None = None,
        department: Department | str | None = None,
        since: str | date | None = None,
        before: str | date | None = None,
        tags: Sequence[str] | None = None,
        today: date = date(2026, 12, 12),
    ) -> list[DocMeta]:
        """Return metadata-only `DocMeta` records authorized for `principal`."""
        ceiling = self._check_research_permission(principal)
        docs = self._require_loaded()

        doc_type_filter = (
            document_type.value
            if isinstance(document_type, DocumentType)
            else str(document_type).strip().lower()
            if document_type
            else None
        )
        dept_filter = (
            department.value
            if isinstance(department, Department)
            else str(department).strip().lower()
            if department
            else None
        )
        since_date = resolve_date_expr(since, today=today)
        before_date = resolve_date_expr(before, today=today)
        tag_filter = {t.strip().lower() for t in (tags or ()) if str(t).strip()}

        results: list[DocMeta] = []
        for entry in docs.values():
            meta = entry.meta
            if meta.access_level > ceiling:
                continue
            if doc_type_filter and meta.document_type != doc_type_filter:
                continue
            if dept_filter and meta.department != dept_filter:
                continue
            if since_date is not None and meta.created_date < since_date:
                continue
            if before_date is not None and meta.created_date > before_date:
                continue
            if tag_filter and not (tag_filter & set(meta.tags)):
                continue
            results.append(meta)

        results.sort(key=lambda m: (m.created_date, m.doc_id))
        return results

    def get_doc_meta(self, principal: Principal, doc_id: str) -> DocMeta | None:
        """Return `DocMeta` for `doc_id` if authorized for `principal`, else `None`."""
        ceiling = self._check_research_permission(principal)
        entry = self._require_loaded().get(doc_id)
        if entry is None or entry.meta.access_level > ceiling:
            return None
        return entry.meta

    def get_sections(
        self,
        principal: Principal,
        doc_id: str,
        headings: Sequence[str] | None = None,
        *,
        spotlight: bool = True,
    ) -> dict[str, str]:
        """Fetch sanitized targeted sections of `doc_id`, enforcing `principal`'s clearance."""
        ceiling = self._check_research_permission(principal)
        entry = self._require_loaded().get(doc_id)
        if entry is None or entry.meta.access_level > ceiling:
            return {}

        wanted = [h.strip().lower() for h in (headings or DEFAULT_SECTIONS) if str(h).strip()]
        selected: dict[str, str] = {}
        for heading, text in entry.sections.items():
            heading_lower = heading.lower()
            if not wanted or any(w in heading_lower for w in wanted):
                clean = (
                    spotlight_document(doc_id, text, title=entry.meta.title, section=heading)
                    if spotlight
                    else sanitize_untrusted_text(text).text
                )
                selected[heading] = clean

        if not selected and entry.body.strip():
            clean_body = (
                spotlight_document(doc_id, entry.body, title=entry.meta.title, section="Body")
                if spotlight
                else sanitize_untrusted_text(entry.body).text
            )
            selected["Body"] = clean_body
        return selected


def matches_doc(doc: DocMeta, query: str) -> bool:
    """Case-insensitive keyword matcher over metadata (`title`, `tags`, `department`, `doc_id`)."""
    tokens = [tok for tok in _WORD_RE.findall(query.lower()) if len(tok) >= 3]
    if not tokens:
        return True
    haystack = " ".join(
        [doc.doc_id, doc.title, doc.department, doc.document_type, *doc.tags]
    ).lower()
    # Match when any query token (or its plural/stem prefix) appears in document metadata.
    for tok in tokens:
        stem = tok[:-1] if tok.endswith("s") and len(tok) > 4 else tok
        if tok in haystack or stem in haystack:
            return True
    return False


def batch_items(items: Sequence[Any], size: int = 4) -> list[list[Any]]:
    """Split `items` into deterministic chunks of at most `size`."""
    chunk_size = max(1, int(size))
    seq = list(items)
    return [seq[i : i + chunk_size] for i in range(0, len(seq), chunk_size)]


def build_sandbox_helpers(
    catalog: DocumentCatalog,
    principal: Principal,
    *,
    today: date,
    default_batch_size: int = 4,
) -> dict[str, Any]:
    """Build the whitelisted pure-sync helper dict injected into the RLM AST sandbox."""

    def list_docs(
        *,
        document_type: str | None = None,
        department: str | None = None,
        since: str | None = None,
        before: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> list[DocMeta]:
        return catalog.list_docs(
            principal,
            document_type=document_type,
            department=department,
            since=since,
            before=before,
            tags=tags,
            today=today,
        )

    def matches(doc: DocMeta, query: str) -> bool:
        return matches_doc(doc, query)

    def batch(items: Sequence[Any], size: int = default_batch_size) -> list[list[Any]]:
        return batch_items(items, size=size)

    def get_sections(doc_id: str, headings: Sequence[str] | None = None) -> dict[str, str]:
        return catalog.get_sections(principal, str(doc_id), headings=headings, spotlight=True)

    def sub_agent(
        task: str,
        doc_ids: Iterable[str],
        depth: int = 1,
        sections: Sequence[str] | None = None,
    ) -> SubAgentTask:
        ids = tuple(str(d).strip() for d in doc_ids if str(d).strip())
        sec_tuple = tuple(str(s) for s in sections) if sections else DEFAULT_SECTIONS
        return SubAgentTask(task=str(task), doc_ids=ids, depth=int(depth), sections=sec_tuple)

    def aggregate(
        findings: Iterable[SubAgentTask],
        group_by: str = "root_cause_category",
    ) -> AggregateRequest:
        tasks = tuple(item for item in findings if isinstance(item, SubAgentTask))
        return AggregateRequest(tasks=tasks, group_by=str(group_by))

    return {
        "list_docs": list_docs,
        "matches": matches,
        "batch": batch,
        "get_sections": get_sections,
        "sub_agent": sub_agent,
        "aggregate": aggregate,
    }
