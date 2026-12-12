"""Ingestion pipeline: parse front-matter -> chunk -> embed -> BM25 -> upsert.

Why: orchestrates end-to-end indexing of `data/documents` with global BM25 IDF fitting
across all chunks before partitioning vectors into `document_type` namespaces, while
accepting injected embedder/sparse/store implementations for deterministic unit tests.

Task: T02  (see docs/todo/T02-*.md)
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from pathlib import Path
from typing import Literal, Protocol

import structlog

from cb_assistant.retrieval.chunking import load_and_chunk_directory
from cb_assistant.retrieval.embeddings import GeminiEmbedder
from cb_assistant.retrieval.models import Chunk, IngestionReport, SparseVector, VectorRecord
from cb_assistant.retrieval.pinecone_store import PineconeStore
from cb_assistant.retrieval.sparse import DEFAULT_BM25_PARAMS_PATH, BM25SparseEncoder

logger = structlog.get_logger(__name__)

DEFAULT_DOCS_DIR = Path(__file__).resolve().parents[3] / "data" / "documents"
NamespaceStrategy = Literal["document_type", "department", "default"]


class EmbedderProtocol(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class SparseEncoderProtocol(Protocol):
    async def afit(self, corpus: list[str]) -> object: ...
    async def asave(self, path: Path) -> Path: ...
    async def aencode_documents(self, texts: list[str]) -> list[SparseVector]: ...


class VectorStoreProtocol(Protocol):
    async def ensure_index(self, *, recreate: bool = False) -> None: ...
    async def upsert(self, namespace: str, records: list[VectorRecord]) -> int: ...


def _resolve_namespace(chunk: Chunk, strategy: NamespaceStrategy) -> str:
    if strategy == "document_type":
        return chunk.document_type.value
    if strategy == "department":
        return chunk.department.value
    return ""


async def ingest_documents(
    *,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    bm25_params_path: Path = DEFAULT_BM25_PARAMS_PATH,
    recreate: bool = False,
    namespace_by: NamespaceStrategy = "document_type",
    max_chars: int = 1200,
    overlap: int = 150,
    embedder: EmbedderProtocol | None = None,
    sparse_encoder: SparseEncoderProtocol | None = None,
    store: VectorStoreProtocol | None = None,
) -> IngestionReport:
    """Parse, chunk, globally fit BM25, embed, and upsert all documents under `docs_dir`."""
    documents, chunks = await asyncio.to_thread(
        load_and_chunk_directory,
        docs_dir,
        max_chars=max_chars,
        overlap=overlap,
    )
    if not chunks:
        return IngestionReport(
            documents_count=len(documents),
            chunks_count=0,
            namespace_counts={},
            bm25_params_path=None,
        )

    active_embedder: EmbedderProtocol = embedder if embedder is not None else GeminiEmbedder()
    active_sparse: SparseEncoderProtocol = (
        sparse_encoder if sparse_encoder is not None else BM25SparseEncoder()
    )
    active_store: VectorStoreProtocol = store if store is not None else PineconeStore()

    texts = [chunk.text for chunk in chunks]

    # Fit BM25 ONCE globally across all chunks so cross-namespace scores stay comparable.
    await active_sparse.afit(texts)
    saved_bm25 = await active_sparse.asave(bm25_params_path)
    sparse_vectors = await active_sparse.aencode_documents(texts)

    dense_vectors = await active_embedder.embed_documents(texts)
    if len(dense_vectors) != len(chunks) or len(sparse_vectors) != len(chunks):
        raise ValueError(
            f"Encoder output mismatch: chunks={len(chunks)}, "
            f"dense={len(dense_vectors)}, sparse={len(sparse_vectors)}"
        )

    await active_store.ensure_index(recreate=recreate)

    grouped: dict[str, list[VectorRecord]] = defaultdict(list)
    for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
        namespace = _resolve_namespace(chunk, namespace_by)
        grouped[namespace].append(
            VectorRecord(
                id=chunk.id,
                values=dense,
                sparse_values=sparse,
                metadata=chunk.to_pinecone_metadata(),
            )
        )

    namespace_counts: dict[str, int] = {}
    for namespace in sorted(grouped):
        records = grouped[namespace]
        upserted = await active_store.upsert(namespace, records)
        namespace_counts[namespace] = upserted

    report = IngestionReport(
        documents_count=len(documents),
        chunks_count=len(chunks),
        namespace_counts=namespace_counts,
        bm25_params_path=str(saved_bm25),
    )
    logger.info(
        "ingestion.completed",
        documents=report.documents_count,
        chunks=report.chunks_count,
        namespaces=report.namespace_counts,
    )
    return report


def format_ingestion_report(report: IngestionReport) -> str:
    """Format an `IngestionReport` into a concise human-readable CLI summary."""
    lines = [
        "Ingestion Report",
        "================",
        f"Documents indexed : {report.documents_count}",
        f"Total chunks      : {report.chunks_count}",
        f"BM25 params       : {report.bm25_params_path or 'n/a'}",
        "Per-namespace counts:",
    ]
    for namespace, count in sorted(report.namespace_counts.items()):
        label = namespace or "(default)"
        lines.append(f"  - {label}: {count}")
    return "\n".join(lines)
