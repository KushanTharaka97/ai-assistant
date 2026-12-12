"""Unit tests for GeminiListwiseReranker ordering, timeout, and graceful fallback."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from cb_assistant.domain import AccessLevel, Department, DocumentType
from cb_assistant.errors import LLMError
from cb_assistant.retrieval.models import RetrievedChunk, ScoreBreakdown, date_to_unix_ts
from cb_assistant.retrieval.reranker import GeminiListwiseReranker


def _chunk(chunk_id: str, doc_id: str, score: float, text: str = "sample") -> RetrievedChunk:
    created = date(2026, 8, 15)
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=f"Title for {doc_id}",
        section="Summary",
        department=Department.PAYMENTS,
        document_type=DocumentType.INCIDENT,
        access_level=AccessLevel.INTERNAL,
        created_date=created,
        created_ts=date_to_unix_ts(created),
        tags=["payments"],
        text=text,
        scores=ScoreBreakdown(hybrid=score),
        namespace="incident",
    )


class _FakeAsyncModel:
    """Minimal runnable-like fake supporting `ainvoke`."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler

    async def ainvoke(self, input_data: Any) -> AIMessage:
        return await self._handler(input_data)


@pytest.mark.asyncio
async def test_reranker_reorders_candidates_and_sets_rerank_rank() -> None:
    candidates = [
        _chunk("c1", "DOC-1", 0.90, "general background"),
        _chunk("c2", "DOC-2", 0.80, "exact answer to duplicate debit"),
        _chunk("c3", "DOC-3", 0.70, "partially related"),
    ]

    async def _respond(_messages: Any) -> AIMessage:
        return AIMessage(content='```json\n{"ranked_ids": ["c2", "c3", "c1"]}\n```')

    reranker = GeminiListwiseReranker(model=_FakeAsyncModel(_respond))  # type: ignore[arg-type]
    ranked = await reranker.rerank("duplicate debit", candidates, top_n=2)

    assert [c.chunk_id for c in ranked] == ["c2", "c3"]
    assert [c.rerank_rank for c in ranked] == [1, 2]
    assert ranked[0].fused_score == 0.80
    assert ranked[0].scores.rerank == 1.0
    assert ranked[1].scores.rerank == 0.5


@pytest.mark.asyncio
async def test_reranker_backfills_missing_ids_from_hybrid_order() -> None:
    candidates = [
        _chunk("c1", "DOC-1", 0.90),
        _chunk("c2", "DOC-2", 0.85),
        _chunk("c3", "DOC-3", 0.80),
    ]

    async def _respond(_messages: Any) -> AIMessage:
        return AIMessage(content='{"ranked_ids": ["c3", "unknown-id"]}')

    reranker = GeminiListwiseReranker(model=_FakeAsyncModel(_respond))  # type: ignore[arg-type]
    ranked = await reranker.rerank("query", candidates, top_n=3)

    assert [c.chunk_id for c in ranked] == ["c3", "c1", "c2"]
    assert [c.rerank_rank for c in ranked] == [1, 2, 3]


@pytest.mark.asyncio
async def test_reranker_falls_back_on_timeout() -> None:
    candidates = [_chunk("c1", "DOC-1", 0.90), _chunk("c2", "DOC-2", 0.80)]

    async def _slow(_messages: Any) -> AIMessage:
        await asyncio.sleep(0.5)
        return AIMessage(content='{"ranked_ids": ["c2", "c1"]}')

    reranker = GeminiListwiseReranker(
        model=_FakeAsyncModel(_slow),  # type: ignore[arg-type]
        timeout_seconds=0.05,
    )
    ranked = await reranker.rerank("query", candidates, top_n=2)

    assert [c.chunk_id for c in ranked] == ["c1", "c2"]
    assert all(c.rerank_rank is None for c in ranked)


@pytest.mark.asyncio
async def test_reranker_falls_back_on_llm_error() -> None:
    candidates = [_chunk("c1", "DOC-1", 0.90), _chunk("c2", "DOC-2", 0.80)]

    async def _fail(_messages: Any) -> AIMessage:
        raise LLMError("upstream down")

    reranker = GeminiListwiseReranker(model=_FakeAsyncModel(_fail))  # type: ignore[arg-type]
    ranked = await reranker.rerank("query", candidates, top_n=2)

    assert [c.chunk_id for c in ranked] == ["c1", "c2"]
    assert all(c.rerank_rank is None for c in ranked)


@pytest.mark.asyncio
async def test_reranker_falls_back_on_malformed_json() -> None:
    candidates = [_chunk("c1", "DOC-1", 0.90), _chunk("c2", "DOC-2", 0.80)]

    async def _bad_json(_messages: Any) -> AIMessage:
        return AIMessage(content="I think c2 is best, sorry not JSON")

    reranker = GeminiListwiseReranker(model=_FakeAsyncModel(_bad_json))  # type: ignore[arg-type]
    ranked = await reranker.rerank("query", candidates, top_n=2)

    assert [c.chunk_id for c in ranked] == ["c1", "c2"]
    assert all(c.rerank_rank is None for c in ranked)


@pytest.mark.asyncio
async def test_reranker_single_candidate_skips_llm_call() -> None:
    called = False

    def _should_not_run(_messages: Any) -> AIMessage:
        nonlocal called
        called = True
        return AIMessage(content='{"ranked_ids": []}')

    reranker = GeminiListwiseReranker(model=RunnableLambda(_should_not_run))
    ranked = await reranker.rerank("query", [_chunk("c1", "DOC-1", 0.95)], top_n=6)

    assert not called
    assert len(ranked) == 1
    assert ranked[0].rerank_rank == 1
