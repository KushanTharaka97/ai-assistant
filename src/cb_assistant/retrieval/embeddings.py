"""Async Gemini embedding wrapper (gemini-embedding-001, 768 dims, task types for doc/query).

Why: `gemini-embedding-001` truncated to 768 dimensions via Matryoshka (`output_dimensionality=768`)
is not unit-normalized by default; this wrapper L2-normalizes every vector, batches document
requests to <=100 items, retries transient 429/5xx errors with exponential backoff, and maps
failures to `VectorDBError`.

Task: T02  (see docs/todo/T02-*.md)
"""

from __future__ import annotations

import math
from typing import Any

import structlog
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from cb_assistant.config import Settings, get_settings
from cb_assistant.errors import VectorDBError

logger = structlog.get_logger(__name__)

MAX_EMBEDDING_BATCH_SIZE = 100
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_RETRYABLE_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "resource_exhausted",
    "rate limit",
    "unavailable",
    "deadline_exceeded",
)


def l2_normalize(vector: list[float]) -> list[float]:
    """Return the L2-normalized copy of `vector` (zero vector returned unchanged)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return list(vector)
    return [v / norm for v in vector]


def _is_retryable_embedding_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in _RETRYABLE_STATUS_CODES:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _RETRYABLE_MARKERS)


class GeminiEmbedder:
    """Async batching wrapper around `GoogleGenerativeAIEmbeddings` with L2 normalization."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: Any | None = None,
        batch_size: int = MAX_EMBEDDING_BATCH_SIZE,
        max_attempts: int = 4,
    ) -> None:
        if not 1 <= batch_size <= MAX_EMBEDDING_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_EMBEDDING_BATCH_SIZE}.")
        cfg = settings or get_settings()
        self._model = cfg.gemini_embedding_model
        self._dim = cfg.embedding_dim
        self._batch_size = batch_size
        self._max_attempts = max_attempts
        self._client = (
            client
            if client is not None
            else GoogleGenerativeAIEmbeddings(
                model=self._model,
                api_key=cfg.google_api_key,
                output_dimensionality=self._dim,
            )
        )

    async def _embed_doc_batch(self, batch: list[str]) -> list[list[float]]:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8.0),
            retry=retry_if_exception(_is_retryable_embedding_error),
            reraise=True,
        ):
            with attempt:
                vectors: list[list[float]] = await self._client.aembed_documents(
                    batch,
                    batch_size=len(batch),
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=self._dim,
                )
                return [l2_normalize(vec) for vec in vectors]
        raise VectorDBError("Embedding retry loop terminated unexpectedly.")

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in batches of <=100 with `RETRIEVAL_DOCUMENT` task type."""
        if not texts:
            return []

        results: list[list[float]] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                batch_vectors = await self._embed_doc_batch(batch)
                results.extend(batch_vectors)
        except VectorDBError:
            raise
        except Exception as exc:
            logger.error(
                "embeddings.documents_failed",
                model=self._model,
                count=len(texts),
                error=type(exc).__name__,
            )
            raise VectorDBError(
                f"Failed to embed {len(texts)} document chunks: {type(exc).__name__}"
            ) from exc
        return results

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query with `RETRIEVAL_QUERY` task type and L2 normalization."""
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self._max_attempts),
                wait=wait_exponential(multiplier=0.5, min=0.5, max=8.0),
                retry=retry_if_exception(_is_retryable_embedding_error),
                reraise=True,
            ):
                with attempt:
                    vector: list[float] = await self._client.aembed_query(
                        text,
                        task_type="RETRIEVAL_QUERY",
                        output_dimensionality=self._dim,
                    )
                    return l2_normalize(vector)
        except VectorDBError:
            raise
        except Exception as exc:
            logger.error("embeddings.query_failed", model=self._model, error=type(exc).__name__)
            raise VectorDBError(f"Failed to embed query: {type(exc).__name__}") from exc
        raise VectorDBError("Query embedding retry loop terminated unexpectedly.")
