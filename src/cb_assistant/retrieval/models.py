"""Pydantic models for documents, chunks, hybrid vectors, search requests, and ingestion reports.

Why: establishes typed boundaries between chunking, dense/sparse encoders, Pinecone
storage, and downstream hybrid retrieval (T04) so metadata schema and score
breakdowns stay consistent.

Task: T02  (see docs/todo/T02-*.md)
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cb_assistant.domain import AccessLevel, Department, DocumentType


def date_to_unix_ts(value: date) -> int:
    """Convert a `date` to midnight-UTC Unix epoch seconds for numeric Pinecone filters."""
    return int(datetime(value.year, value.month, value.day, tzinfo=UTC).timestamp())


class SparseVector(BaseModel):
    """Pinecone-compatible sparse vector representation."""

    model_config = ConfigDict(frozen=True)

    indices: list[int]
    values: list[float]

    @model_validator(mode="after")
    def _validate_lengths(self) -> SparseVector:
        if len(self.indices) != len(self.values):
            raise ValueError(
                f"SparseVector indices ({len(self.indices)}) and values "
                f"({len(self.values)}) must have the same length."
            )
        return self

    def to_pinecone_dict(self) -> dict[str, list[int] | list[float]]:
        """Serialize to Pinecone's `sparse_values` dict shape."""
        return {"indices": list(self.indices), "values": list(self.values)}


class DocumentMeta(BaseModel):
    """Parsed YAML front-matter metadata for a corpus markdown document."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    department: Department
    document_type: DocumentType
    access_level: AccessLevel
    created_date: date
    severity: str | None = None
    tags: list[str] = Field(default_factory=list)

    @field_validator("tags", mode="before")
    @classmethod
    def _coerce_tags_to_strings(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            return [str(item) for item in value]
        return [str(value)]

    @property
    def created_ts(self) -> int:
        """Integer UTC timestamp for Pinecone range filters."""
        return date_to_unix_ts(self.created_date)


class Chunk(BaseModel):
    """A section-aware markdown chunk ready for embedding and indexing."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    section: str = Field(min_length=1)
    department: Department
    document_type: DocumentType
    access_level: AccessLevel
    created_date: date
    created_ts: int
    severity: str | None = None
    tags: list[str] = Field(default_factory=list)
    text: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    def to_pinecone_metadata(self) -> dict[str, Any]:
        """Build the flat Pinecone metadata payload required for RBAC and date filters."""
        metadata: dict[str, Any] = {
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "department": self.department.value,
            "document_type": self.document_type.value,
            "access_level": self.access_level.value,
            "created_date": self.created_date.isoformat(),
            "created_ts": self.created_ts,
            "tags": list(self.tags),
            "text": self.text,
        }
        if self.severity is not None:
            metadata["severity"] = self.severity
        return metadata


class VectorRecord(BaseModel):
    """A fully encoded dense+sparse record ready for Pinecone upsert."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    values: list[float]
    sparse_values: SparseVector
    metadata: dict[str, Any]

    def to_pinecone_dict(self) -> dict[str, Any]:
        """Serialize to the dict format accepted by `Index.upsert`."""
        record: dict[str, Any] = {
            "id": self.id,
            "values": list(self.values),
            "metadata": dict(self.metadata),
        }
        if self.sparse_values.indices:
            record["sparse_values"] = self.sparse_values.to_pinecone_dict()
        return record


class ScoreBreakdown(BaseModel):
    """Retrieval score components for observability and reranking."""

    model_config = ConfigDict(frozen=True)

    hybrid: float
    dense: float | None = None
    sparse: float | None = None
    rerank: float | None = None
    rerank_rank: int | None = Field(default=None, ge=1)


class RetrievedChunk(BaseModel):
    """A retrieved chunk with provenance metadata and score breakdown."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    section: str = Field(min_length=1)
    department: Department
    document_type: DocumentType
    access_level: AccessLevel
    created_date: date
    created_ts: int
    tags: list[str] = Field(default_factory=list)
    text: str = Field(min_length=1)
    scores: ScoreBreakdown
    namespace: str | None = None

    @property
    def dense_score(self) -> float | None:
        """Dense similarity component when available."""
        return self.scores.dense

    @property
    def sparse_score(self) -> float | None:
        """Sparse BM25 component when available."""
        return self.scores.sparse

    @property
    def fused_score(self) -> float:
        """Combined hybrid dot-product score returned by Pinecone."""
        return self.scores.hybrid

    @property
    def rerank_rank(self) -> int | None:
        """1-based rank assigned by the reranker, or `None` if not reranked."""
        return self.scores.rerank_rank


class SearchRequest(BaseModel):
    """Structured hybrid search query parameters (RBAC filter is applied separately)."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1)
    namespaces: list[DocumentType] | None = None
    top_k: int = Field(default=20, ge=1, le=100)
    top_n: int = Field(default=6, ge=1, le=100)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    departments: list[Department] | None = None
    document_types: list[DocumentType] | None = None
    tags: list[str] | None = None
    created_after: date | None = None
    created_before: date | None = None


class IngestionReport(BaseModel):
    """Summary metrics emitted at the end of an ingestion run."""

    model_config = ConfigDict(frozen=True)

    documents_count: int = Field(ge=0)
    chunks_count: int = Field(ge=0)
    namespace_counts: dict[str, int] = Field(default_factory=dict)
    bm25_params_path: str | None = None
