"""Cross-session user profile, preferences, and episodic interaction store (SQLite).

Why: persist user context and past `(question, answer_summary, doc_ids)` records
across sessions with strict `user_id` partitioning, automatic PII redaction, and
`AccessLevel` enforcement so memory personalizes responses without leaking data.

Task: T07  (see docs/todo/T07-*.md)
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

import aiosqlite

from cb_assistant.auth.rbac import max_access_level
from cb_assistant.config import Settings, get_settings
from cb_assistant.domain import AccessLevel, Department, Principal, Role
from cb_assistant.errors import AuthzError, InvalidRequest
from cb_assistant.memory.models import DetailLevel, MemoryRecord, UserContext
from cb_assistant.security.pii import redact_pii

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_VALID_DETAIL_LEVELS: frozenset[str] = frozenset({"concise", "standard", "detailed"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_context (
    user_id TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    role TEXT,
    department TEXT,
    preferred_detail_level TEXT NOT NULL DEFAULT 'standard',
    topics_of_interest TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer_summary TEXT NOT NULL,
    doc_ids TEXT NOT NULL DEFAULT '[]',
    max_access_level TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_interactions_user_created
    ON interactions (user_id, created_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS interactions_fts USING fts5(
    question,
    answer_summary,
    content='interactions',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS interactions_ai AFTER INSERT ON interactions BEGIN
    INSERT INTO interactions_fts(rowid, question, answer_summary)
    VALUES (new.id, new.question, new.answer_summary);
END;

CREATE TRIGGER IF NOT EXISTS interactions_ad AFTER DELETE ON interactions BEGIN
    INSERT INTO interactions_fts(interactions_fts, rowid, question, answer_summary)
    VALUES ('delete', old.id, old.question, old.answer_summary);
END;

CREATE TRIGGER IF NOT EXISTS interactions_au AFTER UPDATE ON interactions BEGIN
    INSERT INTO interactions_fts(interactions_fts, rowid, question, answer_summary)
    VALUES ('delete', old.id, old.question, old.answer_summary);
    INSERT INTO interactions_fts(rowid, question, answer_summary)
    VALUES (new.id, new.question, new.answer_summary);
END;
"""


def _extract_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text) if len(tok) >= 2]


def _build_fts_query(query: str) -> str:
    tokens = _extract_tokens(query)
    if not tokens:
        return ""
    unique_tokens = list(dict.fromkeys(tokens))
    return " OR ".join(f'"{tok}"' for tok in unique_tokens)


def _row_to_record(row: aiosqlite.Row) -> MemoryRecord:
    raw_doc_ids = json.loads(row["doc_ids"]) if row["doc_ids"] else []
    return MemoryRecord(
        id=int(row["id"]),
        user_id=str(row["user_id"]),
        question=str(row["question"]),
        answer_summary=str(row["answer_summary"]),
        doc_ids=[str(d) for d in raw_doc_ids],
        max_access_level=AccessLevel(str(row["max_access_level"])),
        created_at=datetime.fromisoformat(str(row["created_at"])),
    )


class LongTermMemoryStore:
    """Async SQLite store for cross-session `UserContext` and episodic `MemoryRecord`s."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        if db_path is None:
            cfg = settings if settings is not None else get_settings()
            self._db_path = str(cfg.memory_db)
        else:
            self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Open the SQLite connection and ensure schema/FTS5 tables exist."""
        if self._conn is not None:
            return
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self._db_path)
        conn.row_factory = aiosqlite.Row
        await conn.executescript(_SCHEMA_SQL)
        await conn.commit()
        self._conn = conn

    async def close(self) -> None:
        """Close the underlying SQLite connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> LongTermMemoryStore:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            await self.initialize()
        assert self._conn is not None
        return self._conn

    async def get_user_context(self, user_id: str) -> UserContext | None:
        """Return stored `UserContext` for `user_id`, or `None` if not found."""
        cleaned_uid = user_id.strip()
        if not cleaned_uid:
            raise InvalidRequest("user_id must be a non-empty string.")

        conn = await self._require_conn()
        async with conn.execute(
            """
            SELECT user_id, name, role, department,
                   preferred_detail_level, topics_of_interest, updated_at
            FROM user_context
            WHERE user_id = ?
            """,
            (cleaned_uid,),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            return None

        detail_raw = str(row["preferred_detail_level"])
        detail_level: DetailLevel = (
            detail_raw  # type: ignore[assignment]
            if detail_raw in _VALID_DETAIL_LEVELS
            else "standard"
        )
        topics_raw = json.loads(row["topics_of_interest"]) if row["topics_of_interest"] else []
        return UserContext(
            user_id=str(row["user_id"]),
            name=str(row["name"]),
            role=Role(str(row["role"])) if row["role"] else None,
            department=Department(str(row["department"])) if row["department"] else None,
            preferred_detail_level=detail_level,
            topics_of_interest=[str(t) for t in topics_raw],
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
        )

    async def upsert_user_context(self, context: UserContext) -> UserContext:
        """Persist or update `UserContext` for `context.user_id` with PII redaction."""
        clean_name = redact_pii(context.name.strip()).text
        clean_topics = [
            redact_pii(topic.strip()).text for topic in context.topics_of_interest if topic.strip()
        ]
        # Preserve order while deduplicating topics
        deduped_topics = list(dict.fromkeys(clean_topics))
        now = datetime.now(UTC)

        sanitized = UserContext(
            user_id=context.user_id.strip(),
            name=clean_name,
            role=context.role,
            department=context.department,
            preferred_detail_level=context.preferred_detail_level,
            topics_of_interest=deduped_topics,
            updated_at=now,
        )

        conn = await self._require_conn()
        await conn.execute(
            """
            INSERT INTO user_context (
                user_id, name, role, department,
                preferred_detail_level, topics_of_interest, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                name = excluded.name,
                role = excluded.role,
                department = excluded.department,
                preferred_detail_level = excluded.preferred_detail_level,
                topics_of_interest = excluded.topics_of_interest,
                updated_at = excluded.updated_at
            """,
            (
                sanitized.user_id,
                sanitized.name,
                sanitized.role.value if sanitized.role is not None else None,
                sanitized.department.value if sanitized.department is not None else None,
                sanitized.preferred_detail_level,
                json.dumps(sanitized.topics_of_interest),
                sanitized.updated_at.isoformat(),
            ),
        )
        await conn.commit()
        return sanitized

    async def add_interaction(
        self,
        principal: Principal,
        question: str,
        answer_summary: str,
        *,
        doc_ids: Sequence[str] = (),
        content_access_level: AccessLevel = AccessLevel.PUBLIC,
    ) -> MemoryRecord:
        """Record a PII-redacted episodic interaction partitioned by `principal.user_id`.

        Raises `AuthzError` if `content_access_level` exceeds `principal`'s clearance.
        """
        ceiling = max_access_level(principal.role)
        if content_access_level > ceiling:
            raise AuthzError(
                f"Cannot store interaction with access_level={content_access_level.value} "
                f"for role={principal.role.value} (max={ceiling.value})."
            )

        clean_question = redact_pii(question.strip()).text
        clean_summary = redact_pii(answer_summary.strip()).text
        if not clean_question or not clean_summary:
            raise InvalidRequest("question and answer_summary must be non-empty.")

        deduped_doc_ids = list(dict.fromkeys(d.strip() for d in doc_ids if d.strip()))
        now = datetime.now(UTC)

        conn = await self._require_conn()
        cursor = await conn.execute(
            """
            INSERT INTO interactions (
                user_id, question, answer_summary, doc_ids, max_access_level, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                principal.user_id,
                clean_question,
                clean_summary,
                json.dumps(deduped_doc_ids),
                content_access_level.value,
                now.isoformat(),
            ),
        )
        await conn.commit()
        row_id = cursor.lastrowid
        return MemoryRecord(
            id=int(row_id) if row_id is not None else None,
            user_id=principal.user_id,
            question=clean_question,
            answer_summary=clean_summary,
            doc_ids=deduped_doc_ids,
            max_access_level=content_access_level,
            created_at=now,
        )

    async def search_interactions(
        self,
        user_id: str,
        query: str,
        k: int = 5,
        *,
        max_level: AccessLevel | None = None,
    ) -> list[MemoryRecord]:
        """Search past interactions strictly for `user_id` using SQLite FTS5 with overlap fallback.

        When `max_level` is provided, records above `max_level` are filtered out so
        a role downgrade can never surface higher-clearance history.
        """
        cleaned_uid = user_id.strip()
        if not cleaned_uid:
            raise InvalidRequest("user_id must be a non-empty string.")
        if k <= 0:
            return []

        conn = await self._require_conn()
        fts_query = _build_fts_query(query)
        records: list[MemoryRecord] = []

        if fts_query:
            try:
                records = await self._search_fts(conn, cleaned_uid, fts_query, k, max_level)
            except aiosqlite.Error:
                records = await self._search_overlap(conn, cleaned_uid, query, k, max_level)

        if not records and query.strip():
            records = await self._search_overlap(conn, cleaned_uid, query, k, max_level)

        return records[:k]

    async def _search_fts(
        self,
        conn: aiosqlite.Connection,
        user_id: str,
        fts_query: str,
        k: int,
        max_level: AccessLevel | None,
    ) -> list[MemoryRecord]:
        # Fetch extra rows if clearance filtering is active so we can still return up to k.
        fetch_limit = k * 4 if max_level is not None else k
        async with conn.execute(
            """
            SELECT i.id, i.user_id, i.question, i.answer_summary,
                   i.doc_ids, i.max_access_level, i.created_at
            FROM interactions_fts f
            JOIN interactions i ON i.id = f.rowid
            WHERE i.user_id = ? AND interactions_fts MATCH ?
            ORDER BY bm25(interactions_fts), i.created_at DESC
            LIMIT ?
            """,
            (user_id, fts_query, fetch_limit),
        ) as cursor:
            rows = await cursor.fetchall()

        results: list[MemoryRecord] = []
        for row in rows:
            rec = _row_to_record(row)
            if max_level is not None and rec.max_access_level > max_level:
                continue
            results.append(rec)
            if len(results) >= k:
                break
        return results

    async def _search_overlap(
        self,
        conn: aiosqlite.Connection,
        user_id: str,
        query: str,
        k: int,
        max_level: AccessLevel | None,
    ) -> list[MemoryRecord]:
        query_tokens = set(_extract_tokens(query))
        if not query_tokens:
            return []

        async with conn.execute(
            """
            SELECT id, user_id, question, answer_summary,
                   doc_ids, max_access_level, created_at
            FROM interactions
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT 200
            """,
            (user_id,),
        ) as cursor:
            rows = await cursor.fetchall()

        scored: list[tuple[int, MemoryRecord]] = []
        for row in rows:
            rec = _row_to_record(row)
            if max_level is not None and rec.max_access_level > max_level:
                continue
            doc_tokens = set(_extract_tokens(f"{rec.question} {rec.answer_summary}"))
            overlap = len(query_tokens & doc_tokens)
            if overlap > 0:
                scored.append((overlap, rec))

        scored.sort(key=lambda pair: (pair[0], pair[1].created_at), reverse=True)
        return [rec for _, rec in scored[:k]]
