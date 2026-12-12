"""Hybrid retriever: alpha-weighted dense+sparse, namespace fan-out, dedupe, attribution.

Why: combines semantic recall (Gemini dense embeddings) with exact lexical matching
(BM25 sparse vectors for incident/policy IDs like INC-2026-118), enforces server-side
RBAC metadata filters from the verified JWT `Principal`, fans out across document-type
namespaces concurrently, deduplicates by `doc_id#section`, and optionally reranks top-k
candidates into top-n attributed chunks.

Task: T04  (see docs/todo/T04-*.md)
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Any

import structlog
from langsmith import traceable

from cb_assistant.config import Settings, get_settings
from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal
from cb_assistant.errors import InvalidRequest, VectorDBError
from cb_assistant.observability.langsmith import format_retriever_outputs, redact_trace_payload
from cb_assistant.resilience import check_fault_injection
from cb_assistant.retrieval.embeddings import GeminiEmbedder
from cb_assistant.retrieval.filters import allowed_access_levels, build_metadata_filter
from cb_assistant.retrieval.models import (
    RetrievedChunk,
    ScoreBreakdown,
    SparseVector,
    date_to_unix_ts,
)
from cb_assistant.retrieval.pinecone_store import PineconeMatch, PineconeStore
from cb_assistant.retrieval.reranker import GeminiListwiseReranker, Reranker
from cb_assistant.retrieval.sparse import BM25SparseEncoder

logger = structlog.get_logger(__name__)

DEFAULT_HYBRID_ALPHA = 0.6
DEFAULT_TOP_K = 20
DEFAULT_TOP_N = 6

EventEmitter = Callable[[str, dict[str, Any]], None]


def hybrid_score_norm(
    dense: list[float],
    sparse: SparseVector | None,
    alpha: float,
) -> tuple[list[float], SparseVector | None]:
    """Scale dense and sparse query vectors for Pinecone `dotproduct` hybrid search.

    - `alpha == 1.0`: dense-only (sparse vector omitted).
    - `alpha == 0.0`: sparse-only (dense vector zeroed to preserve Pinecone dimensionality).
    - `0.0 < alpha < 1.0`: `dense * alpha` and `sparse * (1 - alpha)`.
    """
    if not 0.0 <= alpha <= 1.0:
        raise InvalidRequest(f"Hybrid alpha must be between 0.0 and 1.0, got {alpha!r}.")

    scaled_dense = [float(v) * alpha for v in dense]

    if alpha == 1.0 or sparse is None or not sparse.indices:
        return scaled_dense, None

    sparse_weight = 1.0 - alpha
    scaled_sparse = SparseVector(
        indices=list(sparse.indices),
        values=[float(v) * sparse_weight for v in sparse.values],
    )
    return scaled_dense, scaled_sparse


def _resolve_namespaces(
    namespaces: Sequence[DocumentType | str] | None,
    document_types: Sequence[DocumentType | str] | None,
) -> list[str]:
    source = namespaces if namespaces is not None else document_types
    if not source:
        return [dt.value for dt in DocumentType]

    resolved: list[str] = []
    seen: set[str] = set()
    for raw in source:
        try:
            dt = raw if isinstance(raw, DocumentType) else DocumentType(str(raw).strip().lower())
        except ValueError as exc:
            raise InvalidRequest(f"Invalid namespace/document_type: {raw!r}") from exc
        if dt.value not in seen:
            seen.add(dt.value)
            resolved.append(dt.value)
    return resolved


def _match_to_chunk(match: PineconeMatch, *, alpha: float) -> RetrievedChunk:
    meta = match.metadata
    created_date_raw = meta.get("created_date")
    created_date = (
        created_date_raw
        if isinstance(created_date_raw, date)
        else date.fromisoformat(str(created_date_raw))
    )
    created_ts = int(meta.get("created_ts", date_to_unix_ts(created_date)))
    tags_raw = meta.get("tags", [])
    tags = [str(t) for t in tags_raw] if isinstance(tags_raw, list) else [str(tags_raw)]

    dense_score = match.score if alpha == 1.0 else None
    sparse_score = match.score if alpha == 0.0 else None

    return RetrievedChunk(
        chunk_id=match.id,
        doc_id=str(meta["doc_id"]),
        title=str(meta["title"]),
        section=str(meta["section"]),
        department=Department(str(meta["department"])),
        document_type=DocumentType(str(meta["document_type"])),
        access_level=AccessLevel(str(meta["access_level"])),
        created_date=created_date,
        created_ts=created_ts,
        tags=tags,
        text=str(meta["text"]),
        scores=ScoreBreakdown(
            hybrid=match.score,
            dense=dense_score,
            sparse=sparse_score,
        ),
        namespace=match.namespace,
    )


def _merge_and_dedupe(
    chunks: list[RetrievedChunk],
    *,
    allowed_levels: set[AccessLevel],
    top_k: int,
) -> list[RetrievedChunk]:
    """Filter defensively by RBAC, sort by fused score descending, dedupe by `doc_id#section`."""
    permitted = [c for c in chunks if c.access_level in allowed_levels]
    permitted.sort(key=lambda c: (-c.scores.hybrid, c.chunk_id))

    deduped: list[RetrievedChunk] = []
    seen_keys: set[str] = set()
    for chunk in permitted:
        key = f"{chunk.doc_id}#{chunk.section}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(chunk)
        if len(deduped) >= top_k:
            break
    return deduped


class HybridRetriever:
    """Async RBAC-filtered hybrid retriever with namespace fan-out and optional reranking."""

    def __init__(
        self,
        *,
        embedder: Any | None = None,
        sparse_encoder: Any | None = None,
        store: Any | None = None,
        reranker: Reranker | None = None,
        settings: Settings | None = None,
        default_alpha: float | None = None,
        embedding_dim: int | None = None,
        event_emitter: EventEmitter | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._sparse_encoder = sparse_encoder
        self._store = store
        self._reranker = reranker
        self._event_emitter = event_emitter
        self._default_alpha = default_alpha
        self._embedding_dim = embedding_dim

    def _cfg(self) -> Settings:
        if self._settings is None:
            self._settings = get_settings()
        return self._settings

    def _get_default_alpha(self) -> float:
        if self._default_alpha is not None:
            return self._default_alpha
        if self._settings is not None:
            return self._settings.hybrid_alpha
        return DEFAULT_HYBRID_ALPHA

    def _get_embedding_dim(self) -> int:
        if self._embedding_dim is not None:
            return self._embedding_dim
        if self._settings is not None:
            return self._settings.embedding_dim
        return self._cfg().embedding_dim

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = GeminiEmbedder(settings=self._cfg())
        return self._embedder

    async def _get_sparse_encoder(self) -> Any:
        if self._sparse_encoder is None:
            self._sparse_encoder = await BM25SparseEncoder.aload()
        return self._sparse_encoder

    def _get_store(self) -> Any:
        if self._store is None:
            self._store = PineconeStore(settings=self._cfg())
        return self._store

    def _get_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = GeminiListwiseReranker(settings=self._settings)
        return self._reranker

    def _emit(self, event_name: str, payload: dict[str, Any]) -> None:
        logger.info(event_name, **payload)
        if self._event_emitter is not None:
            self._event_emitter(event_name, dict(payload))

    async def _encode_query(
        self,
        query: str,
        *,
        alpha: float,
    ) -> tuple[list[float], SparseVector | None]:
        try:
            if alpha == 1.0:
                dense = await self._get_embedder().embed_query(query)
                sparse: SparseVector | None = None
            elif alpha == 0.0:
                encoder = await self._get_sparse_encoder()
                dense = [0.0] * self._get_embedding_dim()
                sparse = await encoder.aencode_query(query)
            else:
                encoder = await self._get_sparse_encoder()
                dense, sparse = await asyncio.gather(
                    self._get_embedder().embed_query(query),
                    encoder.aencode_query(query),
                )
        except VectorDBError:
            raise
        except Exception as exc:
            logger.error("retrieval.encode_failed", error=type(exc).__name__)
            raise VectorDBError(f"Failed to encode search query: {type(exc).__name__}") from exc

        return hybrid_score_norm(dense, sparse, alpha)

    async def _query_namespace(
        self,
        *,
        namespace: str,
        dense: list[float],
        sparse: SparseVector | None,
        top_k: int,
        metadata_filter: dict[str, Any],
    ) -> list[PineconeMatch]:
        try:
            return await self._get_store().query(
                namespace=namespace,
                dense=dense,
                sparse=sparse,
                top_k=top_k,
                metadata_filter=metadata_filter,
            )
        except VectorDBError:
            raise
        except Exception as exc:
            logger.error(
                "retrieval.namespace_query_failed",
                namespace=namespace,
                error=type(exc).__name__,
            )
            raise VectorDBError(
                f"Failed to query knowledge base namespace '{namespace}': {type(exc).__name__}"
            ) from exc

    @traceable(
        run_type="retriever",
        name="hybrid_retriever_search",
        process_inputs=redact_trace_payload,
        process_outputs=format_retriever_outputs,
    )
    async def search(
        self,
        query: str,
        principal: Principal,
        *,
        alpha: float | None = None,
        namespaces: Sequence[DocumentType | str] | None = None,
        top_k: int = DEFAULT_TOP_K,
        top_n: int = DEFAULT_TOP_N,
        departments: Sequence[Department | str] | None = None,
        document_types: Sequence[DocumentType | str] | None = None,
        created_after: date | int | None = None,
        created_before: date | int | None = None,
        tags: Sequence[str] | None = None,
        caller_filter: Mapping[str, Any] | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        """Execute RBAC-filtered hybrid search with namespace fan-out and optional reranking."""
        check_fault_injection("pinecone", settings=self._settings)
        clean_query = query.strip()
        if not clean_query:
            raise InvalidRequest("Search query must not be empty.")
        if top_k < 1 or top_n < 1:
            raise InvalidRequest("top_k and top_n must be positive integers.")

        effective_alpha = self._get_default_alpha() if alpha is None else alpha
        if not 0.0 <= effective_alpha <= 1.0:
            raise InvalidRequest(
                f"Hybrid alpha must be between 0.0 and 1.0, got {effective_alpha!r}."
            )

        target_namespaces = _resolve_namespaces(namespaces, document_types)
        metadata_filter = build_metadata_filter(
            principal,
            departments=departments,
            document_types=document_types,
            created_after=created_after,
            created_before=created_before,
            tags=tags,
            caller_filter=caller_filter,
        )

        started_at = time.perf_counter()
        self._emit(
            "retrieval.started",
            {
                "namespaces": target_namespaces,
                "alpha": effective_alpha,
                "top_k": top_k,
                "top_n": top_n,
            },
        )

        scaled_dense, scaled_sparse = await self._encode_query(clean_query, alpha=effective_alpha)

        namespace_results = await asyncio.gather(
            *(
                self._query_namespace(
                    namespace=ns,
                    dense=scaled_dense,
                    sparse=scaled_sparse,
                    top_k=top_k,
                    metadata_filter=metadata_filter,
                )
                for ns in target_namespaces
            )
        )

        all_chunks = [
            _match_to_chunk(match, alpha=effective_alpha)
            for matches in namespace_results
            for match in matches
        ]
        allowed_levels = set(allowed_access_levels(principal))
        candidates = _merge_and_dedupe(all_chunks, allowed_levels=allowed_levels, top_k=top_k)

        if use_reranker and candidates:
            results = await self._get_reranker().rerank(clean_query, candidates, top_n=top_n)
        else:
            results = candidates[:top_n]

        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        self._emit(
            "retrieval.completed",
            {
                "n_hits": len(results),
                "namespaces": target_namespaces,
                "latency_ms": latency_ms,
            },
        )
        return results
