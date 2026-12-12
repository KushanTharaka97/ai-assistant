"""Unit tests for hybrid retrieval: alpha weighting, fan-out, dedupe, events, RBAC acceptance.

Task: T04  (see docs/todo/T04-*.md)
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal, Role
from cb_assistant.errors import InvalidRequest, VectorDBError
from cb_assistant.retrieval.hybrid import HybridRetriever, hybrid_score_norm
from cb_assistant.retrieval.models import RetrievedChunk, SparseVector, date_to_unix_ts
from cb_assistant.retrieval.pinecone_store import PineconeMatch


class _FakeEmbedder:
    def __init__(self, vector: list[float] | None = None, fail: bool = False) -> None:
        self.vector = vector if vector is not None else [1.0, 0.5, 0.25]
        self.fail = fail
        self.calls: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        if self.fail:
            raise VectorDBError("embedding outage")
        return list(self.vector)


class _FakeSparseEncoder:
    def __init__(self, sparse: SparseVector | None = None, fail: bool = False) -> None:
        self.sparse = (
            sparse if sparse is not None else SparseVector(indices=[10, 42], values=[2.0, 1.0])
        )
        self.fail = fail
        self.calls: list[str] = []

    async def aencode_query(self, query: str) -> SparseVector:
        self.calls.append(query)
        if self.fail:
            raise RuntimeError("bm25 broken")
        return self.sparse


def _matches_filter(metadata: dict[str, Any], flt: dict[str, Any] | None) -> bool:
    """Minimal Pinecone metadata filter evaluator for in-memory fake store."""
    if not flt:
        return True
    if "$and" in flt:
        return all(_matches_filter(metadata, clause) for clause in flt["$and"])
    if "$or" in flt:
        return any(_matches_filter(metadata, clause) for clause in flt["$or"])

    for field, condition in flt.items():
        val = metadata.get(field)
        if isinstance(condition, dict):
            for op, target in condition.items():
                if op == "$in":
                    if isinstance(val, list):
                        if not any(item in target for item in val):
                            return False
                    elif val not in target:
                        return False
                elif op == "$gte":
                    if val is None or val < target:
                        return False
                elif op == "$lte":
                    if val is None or val > target:
                        return False
                elif op == "$eq":
                    if val != target:
                        return False
        elif val != condition:
            return False
    return True


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


def _sparse_dot(a: SparseVector | None, b: SparseVector | None) -> float:
    if a is None or b is None:
        return 0.0
    b_map = dict(zip(b.indices, b.values, strict=True))
    return sum(v * b_map.get(i, 0.0) for i, v in zip(a.indices, a.values, strict=True))


class _FakePineconeStore:
    """In-memory Pinecone store that evaluates metadata filters and dotproduct hybrid scores."""

    def __init__(
        self,
        records: list[dict[str, Any]] | None = None,
        *,
        fail_namespace: str | None = None,
    ) -> None:
        self.records = records or []
        self.fail_namespace = fail_namespace
        self.queries: list[dict[str, Any]] = []

    async def query(
        self,
        *,
        namespace: str,
        dense: list[float],
        sparse: SparseVector | None = None,
        top_k: int = 10,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[PineconeMatch]:
        self.queries.append(
            {
                "namespace": namespace,
                "dense": dense,
                "sparse": sparse,
                "top_k": top_k,
                "metadata_filter": metadata_filter,
            }
        )
        if self.fail_namespace == namespace:
            raise VectorDBError(f"Simulated Pinecone failure in {namespace}")

        hits: list[PineconeMatch] = []
        for rec in self.records:
            if rec["namespace"] != namespace:
                continue
            if not _matches_filter(rec["metadata"], metadata_filter):
                continue
            score = _dot(dense, rec["dense"]) + _sparse_dot(sparse, rec.get("sparse"))
            hits.append(
                PineconeMatch(
                    id=rec["id"],
                    score=score,
                    metadata=rec["metadata"],
                    namespace=namespace,
                )
            )
        hits.sort(key=lambda m: -m.score)
        return hits[:top_k]


class _ReverseReranker:
    """Deterministic fake reranker that reverses candidate order and assigns rerank_rank."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_n: int = 6,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, [c.chunk_id for c in candidates], top_n))
        ordered = list(reversed(candidates))[:top_n]
        return [
            chunk.model_copy(
                update={"scores": chunk.scores.model_copy(update={"rerank_rank": idx})}
            )
            for idx, chunk in enumerate(ordered, start=1)
        ]


def _make_record(
    *,
    chunk_id: str,
    doc_id: str,
    title: str,
    section: str,
    namespace: str,
    access_level: AccessLevel,
    dense: list[float],
    sparse: SparseVector | None = None,
    department: Department = Department.PAYMENTS,
    created: date = date(2026, 8, 15),
    tags: list[str] | None = None,
    text: str = "chunk body",
) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "namespace": namespace,
        "dense": dense,
        "sparse": sparse,
        "metadata": {
            "doc_id": doc_id,
            "title": title,
            "section": section,
            "department": department.value,
            "document_type": namespace,
            "access_level": access_level.value,
            "created_date": created.isoformat(),
            "created_ts": date_to_unix_ts(created),
            "tags": tags or ["payments"],
            "text": text,
        },
    }


def _principal(role: Role) -> Principal:
    return Principal(user_id=f"user-{role.value}", role=role, department=Department.PAYMENTS)


def test_hybrid_score_norm_alpha_extremes_and_blend() -> None:
    dense = [1.0, 0.5]
    sparse = SparseVector(indices=[1, 2], values=[4.0, 2.0])

    # alpha = 1.0 -> dense only, sparse omitted
    d1, s1 = hybrid_score_norm(dense, sparse, alpha=1.0)
    assert d1 == [1.0, 0.5]
    assert s1 is None

    # alpha = 0.0 -> sparse only, dense zeroed
    d0, s0 = hybrid_score_norm(dense, sparse, alpha=0.0)
    assert d0 == [0.0, 0.0]
    assert s0 == SparseVector(indices=[1, 2], values=[4.0, 2.0])

    # alpha = 0.6 -> weighted blend
    db, sb = hybrid_score_norm(dense, sparse, alpha=0.6)
    assert db == pytest.approx([0.6, 0.3])
    assert sb is not None
    assert sb.indices == [1, 2]
    assert sb.values == pytest.approx([1.6, 0.8])


def test_hybrid_score_norm_rejects_out_of_range_alpha() -> None:
    with pytest.raises(InvalidRequest):
        hybrid_score_norm([1.0], None, alpha=1.5)


@pytest.mark.asyncio
async def test_alpha_1_dense_only_and_alpha_0_sparse_only() -> None:
    records = [
        _make_record(
            chunk_id="dense-win#0",
            doc_id="DOC-DENSE",
            title="Conceptual Doc",
            section="Overview",
            namespace="architecture",
            access_level=AccessLevel.INTERNAL,
            dense=[1.0, 0.0, 0.0],
            sparse=SparseVector(indices=[10], values=[0.1]),
        ),
        _make_record(
            chunk_id="sparse-win#0",
            doc_id="DOC-SPARSE",
            title="Exact ID Doc",
            section="Summary",
            namespace="incident",
            access_level=AccessLevel.INTERNAL,
            dense=[0.1, 0.0, 0.0],
            sparse=SparseVector(indices=[10], values=[5.0]),
        ),
    ]
    embedder = _FakeEmbedder(vector=[1.0, 0.0, 0.0])
    sparse_encoder = _FakeSparseEncoder(sparse=SparseVector(indices=[10], values=[1.0]))
    store = _FakePineconeStore(records)
    retriever = HybridRetriever(
        embedder=embedder,
        sparse_encoder=sparse_encoder,
        store=store,
        embedding_dim=3,
    )

    dense_hits = await retriever.search(
        "conceptual architecture",
        _principal(Role.ANALYST),
        alpha=1.0,
        namespaces=[DocumentType.ARCHITECTURE, DocumentType.INCIDENT],
        use_reranker=False,
    )
    assert dense_hits[0].doc_id == "DOC-DENSE"
    assert dense_hits[0].dense_score == pytest.approx(1.0)
    assert dense_hits[0].sparse_score is None
    assert len(sparse_encoder.calls) == 0

    sparse_hits = await retriever.search(
        "INC-2026-137",
        _principal(Role.ANALYST),
        alpha=0.0,
        namespaces=[DocumentType.ARCHITECTURE, DocumentType.INCIDENT],
        use_reranker=False,
    )
    assert sparse_hits[0].doc_id == "DOC-SPARSE"
    assert sparse_hits[0].sparse_score == pytest.approx(5.0)
    assert sparse_hits[0].dense_score is None
    assert len(embedder.calls) == 1  # not called again for alpha=0.0


@pytest.mark.asyncio
async def test_fanout_dedupe_rerank_and_events() -> None:
    records = [
        _make_record(
            chunk_id="doc1-s1-a",
            doc_id="DOC-1",
            title="Payments Runbook",
            section="Recovery",
            namespace="runbook",
            access_level=AccessLevel.INTERNAL,
            dense=[0.9, 0.0, 0.0],
            sparse=SparseVector(indices=[10], values=[1.0]),
        ),
        _make_record(
            chunk_id="doc1-s1-b",
            doc_id="DOC-1",
            title="Payments Runbook",
            section="Recovery",  # duplicate doc_id#section with lower score
            namespace="runbook",
            access_level=AccessLevel.INTERNAL,
            dense=[0.4, 0.0, 0.0],
            sparse=SparseVector(indices=[10], values=[0.5]),
        ),
        _make_record(
            chunk_id="doc2-s1",
            doc_id="DOC-2",
            title="Payments Policy",
            section="Controls",
            namespace="policy",
            access_level=AccessLevel.PUBLIC,
            dense=[0.7, 0.0, 0.0],
            sparse=SparseVector(indices=[10], values=[0.8]),
        ),
    ]
    events: list[tuple[str, dict[str, Any]]] = []
    reranker = _ReverseReranker()
    store = _FakePineconeStore(records)
    retriever = HybridRetriever(
        embedder=_FakeEmbedder(vector=[1.0, 0.0, 0.0]),
        sparse_encoder=_FakeSparseEncoder(sparse=SparseVector(indices=[10], values=[1.0])),
        store=store,
        reranker=reranker,
        embedding_dim=3,
        event_emitter=lambda name, payload: events.append((name, payload)),
    )

    hits = await retriever.search(
        "payments recovery",
        _principal(Role.VIEWER),
        namespaces=[DocumentType.RUNBOOK, DocumentType.POLICY],
        top_k=20,
        top_n=6,
    )

    # Deduplicated DOC-1#Recovery (kept higher-scoring doc1-s1-a), then reversed by fake reranker
    assert [h.chunk_id for h in hits] == ["doc2-s1", "doc1-s1-a"]
    assert [h.rerank_rank for h in hits] == [1, 2]
    assert hits[1].fused_score > hits[0].fused_score

    assert [name for name, _ in events] == ["retrieval.started", "retrieval.completed"]
    completed = events[1][1]
    assert completed["n_hits"] == 2
    assert completed["namespaces"] == ["runbook", "policy"]
    assert isinstance(completed["latency_ms"], float)
    assert completed["latency_ms"] >= 0.0


@pytest.mark.asyncio
async def test_vector_db_failure_raises_vector_db_error() -> None:
    store = _FakePineconeStore([], fail_namespace="incident")
    retriever = HybridRetriever(
        embedder=_FakeEmbedder(),
        sparse_encoder=_FakeSparseEncoder(),
        store=store,
        embedding_dim=3,
    )

    with pytest.raises(VectorDBError):
        await retriever.search(
            "INC-2026-118",
            _principal(Role.ANALYST),
            namespaces=[DocumentType.INCIDENT],
            use_reranker=False,
        )


@pytest.mark.asyncio
async def test_acceptance_viewer_vs_analyst_on_inc_2026_118() -> None:
    """T04 Acceptance: Viewer asking about INC-2026-118 gets zero hits; Analyst gets it."""
    records = [
        _make_record(
            chunk_id="INC-2026-118#summary#0",
            doc_id="INC-2026-118",
            title="Duplicate debits on bill and transfer payments after message queue rebalance",
            section="Summary",
            namespace="incident",
            access_level=AccessLevel.CONFIDENTIAL,
            dense=[0.95, 0.1, 0.0],
            sparse=SparseVector(indices=[10], values=[3.0]),
            tags=["payments", "duplicate-debit", "kafka"],
            text="1,240 customers were debited twice during partition rebalance.",
        ),
        _make_record(
            chunk_id="RB-PAY-001#summary#0",
            doc_id="RB-PAY-001",
            title="Payments Queue Runbook",
            section="Summary",
            namespace="runbook",
            access_level=AccessLevel.INTERNAL,
            dense=[0.6, 0.1, 0.0],
            sparse=SparseVector(indices=[10], values=[1.0]),
            tags=["payments", "kafka"],
            text="Standard queue monitoring steps.",
        ),
    ]
    store = _FakePineconeStore(records)
    retriever = HybridRetriever(
        embedder=_FakeEmbedder(vector=[1.0, 0.0, 0.0]),
        sparse_encoder=_FakeSparseEncoder(sparse=SparseVector(indices=[10], values=[1.0])),
        store=store,
        embedding_dim=3,
    )

    viewer_hits = await retriever.search(
        "What happened in INC-2026-118?",
        _principal(Role.VIEWER),
        use_reranker=False,
    )
    assert all(hit.doc_id != "INC-2026-118" for hit in viewer_hits)
    assert [hit.doc_id for hit in viewer_hits] == ["RB-PAY-001"]

    analyst_hits = await retriever.search(
        "What happened in INC-2026-118?",
        _principal(Role.ANALYST),
        use_reranker=False,
    )
    assert any(hit.doc_id == "INC-2026-118" for hit in analyst_hits)
    assert analyst_hits[0].doc_id == "INC-2026-118"
    assert analyst_hits[0].access_level == AccessLevel.CONFIDENTIAL
