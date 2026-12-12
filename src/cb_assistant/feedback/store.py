"""SQLite feedback store (thumbs up/down + PII-redacted comments) and weekly low-rated report.

Why: persists user feedback across sessions tied strictly to JWT `user_id` and optional
LangSmith `run_id`, and generates weekly low-rated answer summaries so engineers can
systematically tune prompts, `HYBRID_ALPHA`, and corpus coverage.

Task: T15  (see docs/todo/T15-*.md)
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

import aiosqlite
from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.security.pii import redact_pii

DEFAULT_FEEDBACK_DB = Path("./.data/feedback.sqlite")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL,
    department TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    run_id TEXT,
    rating TEXT NOT NULL,
    comment TEXT NOT NULL DEFAULT '',
    pii_redacted INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_feedback_rating_ts
    ON feedback (rating, ts DESC);
"""


class FeedbackRecord(BaseModel):
    """Persisted user feedback entry."""

    model_config = ConfigDict(frozen=True)

    id: int | None = None
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    user_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    department: str = Field(min_length=1)
    thread_id: str = Field(min_length=1)
    message_id: str = Field(min_length=1)
    run_id: str | None = None
    rating: Literal["up", "down"]
    comment: str = ""
    pii_redacted: bool = False


class FeedbackStore:
    """Async SQLite store for user feedback and weekly low-rated reporting."""

    def __init__(self, db_path: Path | str = DEFAULT_FEEDBACK_DB) -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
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
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> FeedbackStore:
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

    async def add_feedback(
        self,
        *,
        user_id: str,
        role: str,
        department: str,
        thread_id: str,
        message_id: str,
        rating: Literal["up", "down"],
        comment: str = "",
        run_id: str | None = None,
        ts: datetime | None = None,
    ) -> FeedbackRecord:
        """Persist a PII-redacted feedback entry."""
        redaction = redact_pii(comment.strip())
        timestamp = ts if ts is not None else datetime.now(UTC)

        conn = await self._require_conn()
        cursor = await conn.execute(
            """
            INSERT INTO feedback (
                ts, user_id, role, department, thread_id, message_id,
                run_id, rating, comment, pii_redacted
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp.isoformat(),
                user_id,
                role,
                department,
                thread_id,
                message_id,
                run_id,
                rating,
                redaction.text,
                1 if redaction.had_pii else 0,
            ),
        )
        await conn.commit()
        return FeedbackRecord(
            id=int(cursor.lastrowid) if cursor.lastrowid is not None else None,
            ts=timestamp,
            user_id=user_id,
            role=role,
            department=department,
            thread_id=thread_id,
            message_id=message_id,
            run_id=run_id,
            rating=rating,
            comment=redaction.text,
            pii_redacted=redaction.had_pii,
        )

    async def list_low_rated(
        self,
        *,
        since_days: int = 7,
        limit: int = 100,
        now: datetime | None = None,
    ) -> list[FeedbackRecord]:
        """Return thumbs-down feedback entries from the last `since_days` days."""
        ref = now if now is not None else datetime.now(UTC)
        cutoff = (ref - timedelta(days=max(1, since_days))).isoformat()

        conn = await self._require_conn()
        async with conn.execute(
            """
            SELECT id, ts, user_id, role, department, thread_id, message_id,
                   run_id, rating, comment, pii_redacted
            FROM feedback
            WHERE rating = 'down' AND ts >= ?
            ORDER BY ts DESC
            LIMIT ?
            """,
            (cutoff, limit),
        ) as cursor:
            rows = await cursor.fetchall()

        return [
            FeedbackRecord(
                id=int(r["id"]),
                ts=datetime.fromisoformat(str(r["ts"])),
                user_id=str(r["user_id"]),
                role=str(r["role"]),
                department=str(r["department"]),
                thread_id=str(r["thread_id"]),
                message_id=str(r["message_id"]),
                run_id=str(r["run_id"]) if r["run_id"] else None,
                rating="down",
                comment=str(r["comment"]),
                pii_redacted=bool(r["pii_redacted"]),
            )
            for r in rows
        ]

    async def summary_stats(
        self, *, since_days: int = 7, now: datetime | None = None
    ) -> dict[str, int]:
        """Return `{up, down, total}` counts over the last `since_days` days."""
        ref = now if now is not None else datetime.now(UTC)
        cutoff = (ref - timedelta(days=max(1, since_days))).isoformat()

        conn = await self._require_conn()
        async with conn.execute(
            "SELECT rating, COUNT(*) AS cnt FROM feedback WHERE ts >= ? GROUP BY rating",
            (cutoff,),
        ) as cursor:
            rows = await cursor.fetchall()

        counts = {"up": 0, "down": 0}
        for row in rows:
            key = str(row["rating"])
            if key in counts:
                counts[key] = int(row["cnt"])
        counts["total"] = counts["up"] + counts["down"]
        return counts


async def generate_weekly_low_rated_report(
    store: FeedbackStore,
    *,
    since_days: int = 7,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Generate a weekly summary of low-rated answers with prompt/retrieval tuning hints."""
    stats = await store.summary_stats(since_days=since_days, now=now)
    low_rated = await store.list_low_rated(since_days=since_days, now=now)

    by_role = Counter(rec.role for rec in low_rated)
    by_dept = Counter(rec.department for rec in low_rated)
    recommendations: list[str] = []

    comments_blob = " ".join(rec.comment.lower() for rec in low_rated)
    if any(k in comments_blob for k in ("missing", "not found", "wrong doc", "id", "inc-")):
        recommendations.append(
            "Lower HYBRID_ALPHA slightly (e.g. 0.6 -> 0.5) to boost BM25 exact ID/term recall."
        )
    if any(k in comments_blob for k in ("citation", "hallucinat", "verbose", "tone")):
        recommendations.append(
            "Tighten response.md grounding instructions and add failing examples to golden set."
        )
    if not recommendations and low_rated:
        recommendations.append(
            "Inspect linked LangSmith run_ids to triage retrieval recall vs synthesis quality."
        )

    return {
        "window_days": since_days,
        "stats": stats,
        "low_rated_count": len(low_rated),
        "by_role": dict(by_role),
        "by_department": dict(by_dept),
        "recommendations": recommendations,
        "items": [rec.model_dump(mode="json") for rec in low_rated],
    }
