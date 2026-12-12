"""BM25 sparse encoder (fit, persist params, encode docs/queries).

Why: **BM25 is fitted ONCE globally on all chunks across all namespaces, never per
namespace.** Hybrid search (T04) fans a query out over multiple `document_type`
namespaces and merges scores; fitting a single global IDF vocabulary ensures sparse
scores remain directly comparable across namespaces.

Task: T02  (see docs/todo/T02-*.md)
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from pinecone_text.sparse import BM25Encoder

from cb_assistant.errors import VectorDBError
from cb_assistant.retrieval.models import SparseVector

DEFAULT_BM25_PARAMS_PATH = Path(".data/bm25_params.json")


def _to_sparse_vector(raw: dict[str, Any]) -> SparseVector:
    return SparseVector(
        indices=[int(i) for i in raw.get("indices", [])],
        values=[float(v) for v in raw.get("values", [])],
    )


class BM25SparseEncoder:
    """Thin wrapper around `pinecone_text.sparse.BM25Encoder` with async helpers."""

    def __init__(self, encoder: BM25Encoder | None = None) -> None:
        self._encoder = encoder if encoder is not None else BM25Encoder()

    def fit(self, corpus: list[str]) -> BM25SparseEncoder:
        """Fit BM25 IDF statistics once across the entire chunk corpus."""
        if not corpus:
            raise ValueError("Cannot fit BM25SparseEncoder on an empty corpus.")
        self._encoder.fit(corpus)
        return self

    def save(self, path: Path = DEFAULT_BM25_PARAMS_PATH) -> Path:
        """Persist fitted BM25 parameters to JSON so query-time encoding matches ingestion."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._encoder.dump(str(path))
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_BM25_PARAMS_PATH) -> BM25SparseEncoder:
        """Load previously fitted BM25 parameters from disk."""
        if not path.exists():
            raise VectorDBError(f"BM25 parameters file not found at {path}")
        try:
            encoder = BM25Encoder()
            encoder.load(str(path))
            return cls(encoder=encoder)
        except Exception as exc:
            raise VectorDBError(f"Failed to load BM25 parameters from {path}") from exc

    def encode_documents(self, texts: list[str]) -> list[SparseVector]:
        """Encode document chunks into sparse vectors."""
        if not texts:
            return []
        encoded = self._encoder.encode_documents(texts)
        if isinstance(encoded, dict):
            return [_to_sparse_vector(encoded)]
        return [_to_sparse_vector(item) for item in encoded]

    def encode_query(self, query: str) -> SparseVector:
        """Encode a single search query into a sparse vector."""
        encoded = self._encoder.encode_queries(query)
        return _to_sparse_vector(encoded)

    async def afit(self, corpus: list[str]) -> BM25SparseEncoder:
        """Async wrapper around `fit`."""
        return await asyncio.to_thread(self.fit, corpus)

    async def asave(self, path: Path = DEFAULT_BM25_PARAMS_PATH) -> Path:
        """Async wrapper around `save`."""
        return await asyncio.to_thread(self.save, path)

    @classmethod
    async def aload(cls, path: Path = DEFAULT_BM25_PARAMS_PATH) -> BM25SparseEncoder:
        """Async wrapper around `load`."""
        return await asyncio.to_thread(cls.load, path)

    async def aencode_documents(self, texts: list[str]) -> list[SparseVector]:
        """Async wrapper around `encode_documents`."""
        return await asyncio.to_thread(self.encode_documents, texts)

    async def aencode_query(self, query: str) -> SparseVector:
        """Async wrapper around `encode_query`."""
        return await asyncio.to_thread(self.encode_query, query)
