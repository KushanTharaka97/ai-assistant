"""Unit tests for embeddings, BM25 sparse encoder, Pinecone store, and ingestion pipeline.

Uses fakes only — zero live Gemini or Pinecone API calls.

Task: T02  (see docs/todo/T02-*.md)
"""

from __future__ import annotations

import math
import secrets
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from cb_assistant.config import Settings
from cb_assistant.errors import VectorDBError
from cb_assistant.retrieval.embeddings import GeminiEmbedder, l2_normalize
from cb_assistant.retrieval.ingest import format_ingestion_report, ingest_documents
from cb_assistant.retrieval.models import SparseVector, VectorRecord
from cb_assistant.retrieval.pinecone_store import PineconeStore
from cb_assistant.retrieval.sparse import BM25SparseEncoder

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "documents"


def _test_settings() -> Settings:
    return Settings(
        google_api_key=SecretStr("fake-google-key"),
        pinecone_api_key=SecretStr("fake-pinecone-key"),
        jwt_secret=SecretStr(secrets.token_hex(32)),
        embedding_dim=4,
    )


class _FakeGeminiClient:
    def __init__(self, fail_first: int = 0) -> None:
        self.doc_batches: list[list[str]] = []
        self.task_types: list[str | None] = []
        self._remaining_failures = fail_first

    async def aembed_documents(
        self,
        texts: list[str],
        *,
        batch_size: int = 100,
        task_type: str | None = None,
        output_dimensionality: int | None = None,
    ) -> list[list[float]]:
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        self.doc_batches.append(list(texts))
        self.task_types.append(task_type)
        dim = output_dimensionality or 4
        return [[3.0, 4.0] + [0.0] * (dim - 2) for _ in texts]

    async def aembed_query(
        self,
        text: str,
        *,
        task_type: str | None = None,
        output_dimensionality: int | None = None,
    ) -> list[float]:
        self.task_types.append(task_type)
        dim = output_dimensionality or 4
        return [0.0, 3.0, 4.0] + [0.0] * (dim - 3)


async def test_embedder_batches_normalizes_and_retries() -> None:
    fake_client = _FakeGeminiClient(fail_first=1)
    embedder = GeminiEmbedder(
        settings=_test_settings(),
        client=fake_client,
        batch_size=2,
        max_attempts=3,
    )

    doc_vecs = await embedder.embed_documents(["a", "b", "c", "d", "e"])
    assert len(doc_vecs) == 5
    assert [len(b) for b in fake_client.doc_batches] == [2, 2, 1]
    assert all(tt == "RETRIEVAL_DOCUMENT" for tt in fake_client.task_types)
    for vec in doc_vecs:
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-6)
        assert vec[0] == pytest.approx(0.6)
        assert vec[1] == pytest.approx(0.8)

    query_vec = await embedder.embed_query("duplicate debits")
    assert fake_client.task_types[-1] == "RETRIEVAL_QUERY"
    assert math.isclose(math.sqrt(sum(v * v for v in query_vec)), 1.0, rel_tol=1e-6)
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


async def test_bm25_fit_save_load_encode(tmp_path: Path) -> None:
    corpus = [
        "Duplicate debits on bill payments after kafka consumer rebalance",
        "Core banking ledger reconciliation procedure and incident runbook",
        "Card authorization timeout policy and fraud thresholds",
    ]
    params_path = tmp_path / "bm25_params.json"
    encoder = BM25SparseEncoder()
    await encoder.afit(corpus)
    saved = await encoder.asave(params_path)
    assert saved.exists()

    reloaded = await BM25SparseEncoder.aload(params_path)
    doc_sparse = await reloaded.aencode_documents(corpus)
    assert len(doc_sparse) == 3
    assert all(len(sv.indices) > 0 for sv in doc_sparse)

    query_sparse = await reloaded.aencode_query("kafka consumer rebalance")
    assert len(query_sparse.indices) > 0
    assert len(query_sparse.indices) == len(query_sparse.values)

    with pytest.raises(VectorDBError):
        await BM25SparseEncoder.aload(tmp_path / "missing.json")


class _FakePineconeIndex:
    def __init__(self) -> None:
        self.upserts: dict[str, list[dict[str, Any]]] = {}

    def upsert(self, *, vectors: list[dict[str, Any]], namespace: str) -> None:
        self.upserts.setdefault(namespace, []).extend(vectors)

    def query(self, **kwargs: Any) -> dict[str, Any]:
        ns = kwargs["namespace"]
        return {
            "matches": [
                {
                    "id": "INC-2026-118#root-cause",
                    "score": 0.91,
                    "metadata": {"doc_id": "INC-2026-118", "namespace": ns},
                }
            ]
        }


class _FakePineconeClient:
    def __init__(self, initially_exists: bool = True) -> None:
        self.exists = initially_exists
        self.deleted: list[str] = []
        self.created: list[dict[str, Any]] = []
        self.index_obj = _FakePineconeIndex()

    def has_index(self, name: str) -> bool:
        return self.exists

    def delete_index(self, name: str) -> None:
        self.deleted.append(name)
        self.exists = False

    def create_index(self, **kwargs: Any) -> None:
        self.created.append(kwargs)
        self.exists = True

    def Index(self, name: str) -> _FakePineconeIndex:  # noqa: N802
        return self.index_obj


async def test_pinecone_store_ensure_upsert_query() -> None:
    fake_client = _FakePineconeClient(initially_exists=True)
    store = PineconeStore(settings=_test_settings(), client=fake_client, upsert_batch_size=2)

    await store.ensure_index(recreate=True)
    assert fake_client.deleted == ["cb-knowledge"]
    assert len(fake_client.created) == 1
    assert fake_client.created[0]["metric"] == "dotproduct"
    assert fake_client.created[0]["dimension"] == 4

    records = [
        VectorRecord(
            id=f"DOC#{i}",
            values=[0.5, 0.5, 0.5, 0.5],
            sparse_values=SparseVector(indices=[1, 2], values=[0.4, 0.6]),
            metadata={"doc_id": "DOC"},
        )
        for i in range(3)
    ]
    count = await store.upsert("incident", records)
    assert count == 3
    assert len(fake_client.index_obj.upserts["incident"]) == 3

    matches = await store.query(
        namespace="incident",
        dense=[0.5, 0.5, 0.5, 0.5],
        sparse=SparseVector(indices=[1], values=[0.9]),
        top_k=5,
        metadata_filter={"access_level": {"$in": ["public", "internal"]}},
    )
    assert len(matches) == 1
    assert matches[0].id == "INC-2026-118#root-cause"
    assert matches[0].namespace == "incident"


class _FakeEmbedder:
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class _FakeStore:
    def __init__(self) -> None:
        self.ensure_calls: list[bool] = []
        self.upserted: dict[str, list[VectorRecord]] = {}

    async def ensure_index(self, *, recreate: bool = False) -> None:
        self.ensure_calls.append(recreate)

    async def upsert(self, namespace: str, records: list[VectorRecord]) -> int:
        self.upserted.setdefault(namespace, []).extend(records)
        return len(records)


async def test_ingest_documents_end_to_end_with_fakes(tmp_path: Path) -> None:
    bm25_path = tmp_path / "bm25_params.json"
    fake_store = _FakeStore()

    report = await ingest_documents(
        docs_dir=DOCS_DIR,
        bm25_params_path=bm25_path,
        recreate=True,
        namespace_by="document_type",
        embedder=_FakeEmbedder(),
        sparse_encoder=BM25SparseEncoder(),
        store=fake_store,
    )

    assert report.documents_count == 30
    assert report.chunks_count > 30
    assert sum(report.namespace_counts.values()) == report.chunks_count
    assert set(report.namespace_counts.keys()) == {
        "architecture",
        "incident",
        "meeting_notes",
        "policy",
        "product_spec",
        "runbook",
    }
    assert fake_store.ensure_calls == [True]
    assert bm25_path.exists()

    summary = format_ingestion_report(report)
    assert "Documents indexed : 30" in summary
    assert "incident:" in summary


def test_embedding_retry_delay_parser_honors_google_429_hint() -> None:
    from cb_assistant.retrieval.embeddings import _parse_retry_delay_seconds

    msg_1 = RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 29.050165624s.")
    assert _parse_retry_delay_seconds(msg_1) == pytest.approx(30.050165624, rel=1e-3)

    msg_2 = RuntimeError("{'retryDelay': '18s'}")
    assert _parse_retry_delay_seconds(msg_2) == 19.0

    msg_3 = RuntimeError("transient 503 unavailable")
    assert _parse_retry_delay_seconds(msg_3) is None
