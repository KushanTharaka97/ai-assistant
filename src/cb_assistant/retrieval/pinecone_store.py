"""Async Pinecone client wrapper: create index, upsert, query, namespaces, metadata filters.

Why: isolates blocking Pinecone SDK calls behind `asyncio.to_thread`, enforces the
`dotproduct` metric required for hybrid sparse-dense search, and translates SDK
exceptions into domain `VectorDBError`s.

Task: T02  (see docs/todo/T02-*.md)
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog
from pinecone import Pinecone, ServerlessSpec
from pydantic import BaseModel, ConfigDict

from cb_assistant.config import Settings, get_settings
from cb_assistant.errors import VectorDBError
from cb_assistant.retrieval.models import SparseVector, VectorRecord

logger = structlog.get_logger(__name__)

DEFAULT_UPSERT_BATCH_SIZE = 100


class PineconeMatch(BaseModel):
    """Normalized match returned from a Pinecone namespace query."""

    model_config = ConfigDict(frozen=True)

    id: str
    score: float
    metadata: dict[str, Any]
    namespace: str


def _parse_match(raw: Any, namespace: str) -> PineconeMatch:
    if isinstance(raw, dict):
        return PineconeMatch(
            id=str(raw["id"]),
            score=float(raw["score"]),
            metadata=dict(raw.get("metadata") or {}),
            namespace=namespace,
        )
    return PineconeMatch(
        id=str(raw.id),
        score=float(raw.score),
        metadata=dict(raw.metadata or {}),
        namespace=namespace,
    )


class PineconeStore:
    """Async wrapper around the Pinecone serverless index for hybrid dense+sparse vectors."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: Any | None = None,
        index: Any | None = None,
        upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    ) -> None:
        cfg = settings or get_settings()
        self._index_name = cfg.pinecone_index
        self._dim = cfg.embedding_dim
        self._cloud = cfg.pinecone_cloud
        self._region = cfg.pinecone_region
        self._upsert_batch_size = upsert_batch_size
        self._api_key = cfg.pinecone_api_key.get_secret_value()
        self._client = client
        self._index = index

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = Pinecone(api_key=self._api_key)
        return self._client

    def _get_index(self) -> Any:
        if self._index is None:
            self._index = self._get_client().Index(self._index_name)
        return self._index

    def _ensure_index_sync(self, *, recreate: bool) -> None:
        client = self._get_client()
        exists = bool(client.has_index(self._index_name))
        if exists and recreate:
            logger.info("pinecone.deleting_index", index=self._index_name)
            client.delete_index(self._index_name)
            self._index = None
            exists = False

        if not exists:
            logger.info(
                "pinecone.creating_index",
                index=self._index_name,
                dimension=self._dim,
                metric="dotproduct",
                cloud=self._cloud,
                region=self._region,
            )
            client.create_index(
                name=self._index_name,
                dimension=self._dim,
                metric="dotproduct",
                spec=ServerlessSpec(cloud=self._cloud, region=self._region),
            )
            self._index = None

    async def ensure_index(self, *, recreate: bool = False) -> None:
        """Ensure the serverless `dotproduct` index exists, optionally recreating it."""
        try:
            await asyncio.to_thread(self._ensure_index_sync, recreate=recreate)
        except Exception as exc:
            logger.error(
                "pinecone.ensure_index_failed",
                index=self._index_name,
                error=type(exc).__name__,
            )
            raise VectorDBError(
                f"Failed to ensure Pinecone index '{self._index_name}': {type(exc).__name__}"
            ) from exc

    def _upsert_batch_sync(self, namespace: str, vectors: list[dict[str, Any]]) -> None:
        self._get_index().upsert(vectors=vectors, namespace=namespace)

    async def upsert(self, namespace: str, records: list[VectorRecord]) -> int:
        """Upsert hybrid `VectorRecord`s into `namespace` in bounded batches."""
        if not records:
            return 0
        try:
            for start in range(0, len(records), self._upsert_batch_size):
                window = records[start : start + self._upsert_batch_size]
                batch = [r.to_pinecone_dict() for r in window]
                await asyncio.to_thread(self._upsert_batch_sync, namespace, batch)
        except Exception as exc:
            logger.error(
                "pinecone.upsert_failed",
                index=self._index_name,
                namespace=namespace,
                count=len(records),
                error=type(exc).__name__,
            )
            raise VectorDBError(
                f"Failed to upsert {len(records)} vectors into namespace '{namespace}'"
            ) from exc
        return len(records)

    def _query_sync(
        self,
        *,
        namespace: str,
        dense: list[float],
        sparse: SparseVector | None,
        top_k: int,
        metadata_filter: dict[str, Any] | None,
    ) -> list[PineconeMatch]:
        kwargs: dict[str, Any] = {
            "vector": dense,
            "top_k": top_k,
            "namespace": namespace,
            "include_metadata": True,
        }
        if sparse is not None and sparse.indices:
            kwargs["sparse_vector"] = sparse.to_pinecone_dict()
        if metadata_filter:
            kwargs["filter"] = metadata_filter

        response = self._get_index().query(**kwargs)
        raw_matches = (
            response.get("matches", [])
            if isinstance(response, dict)
            else getattr(response, "matches", [])
        )
        return [_parse_match(item, namespace=namespace) for item in raw_matches]

    async def query(
        self,
        *,
        namespace: str,
        dense: list[float],
        sparse: SparseVector | None = None,
        top_k: int = 10,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[PineconeMatch]:
        """Query a single Pinecone namespace with dense, optional sparse, and metadata filter."""
        try:
            return await asyncio.to_thread(
                self._query_sync,
                namespace=namespace,
                dense=dense,
                sparse=sparse,
                top_k=top_k,
                metadata_filter=metadata_filter,
            )
        except Exception as exc:
            logger.error(
                "pinecone.query_failed",
                index=self._index_name,
                namespace=namespace,
                error=type(exc).__name__,
            )
            raise VectorDBError(
                f"Failed to query Pinecone namespace '{namespace}'"
            ) from exc
