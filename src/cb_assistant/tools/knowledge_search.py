"""Knowledge Search Tool wrapping the hybrid retriever.

Why: exposes `HybridRetriever` through `ToolGateway` so agents can query the enterprise
knowledge base while RBAC access levels remain strictly bound to the verified `Principal`.

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

from datetime import date
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.auth.rbac import Permission
from cb_assistant.domain import Department, DocumentType, Principal
from cb_assistant.retrieval.hybrid import DEFAULT_TOP_K, DEFAULT_TOP_N, HybridRetriever
from cb_assistant.retrieval.models import RetrievedChunk
from cb_assistant.tools.base import BaseTool, ToolRisk


class RetrieverProtocol(Protocol):
    async def search(
        self,
        query: str,
        principal: Principal,
        *,
        alpha: float | None = None,
        namespaces: list[DocumentType] | None = None,
        top_k: int = DEFAULT_TOP_K,
        top_n: int = DEFAULT_TOP_N,
        departments: list[Department] | None = None,
        document_types: list[DocumentType] | None = None,
        created_after: date | None = None,
        created_before: date | None = None,
        tags: list[str] | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]: ...


class KnowledgeSearchArgs(BaseModel):
    """Validated arguments for `knowledge_search`."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=1000)
    top_n: int = Field(default=DEFAULT_TOP_N, ge=1, le=20)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    departments: list[Department] | None = None
    document_types: list[DocumentType] | None = None
    created_after: date | None = None
    created_before: date | None = None
    tags: list[str] | None = None
    use_reranker: bool = True


def _serialize_chunk(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "title": chunk.title,
        "section": chunk.section,
        "department": chunk.department.value,
        "document_type": chunk.document_type.value,
        "access_level": chunk.access_level.value,
        "created_date": chunk.created_date.isoformat(),
        "tags": list(chunk.tags),
        "score": chunk.scores.rerank if chunk.scores.rerank is not None else chunk.scores.hybrid,
        "text": chunk.text,
    }


class KnowledgeSearchTool(BaseTool):
    """Viewer+ tool wrapping `HybridRetriever` with JWT-enforced RBAC filtering."""

    name: ClassVar[str] = "knowledge_search"
    description: ClassVar[str] = (
        "Search Commercial Bank internal knowledge documents (policies, runbooks, incidents, "
        "architecture, specs, meeting notes) filtered by the caller's RBAC clearance."
    )
    args_schema: ClassVar[type[BaseModel]] = KnowledgeSearchArgs
    required_permission: ClassVar[Permission] = Permission.KNOWLEDGE_SEARCH
    risk_level: ClassVar[ToolRisk] = ToolRisk.LOW
    requires_hitl: ClassVar[bool] = False

    def __init__(self, retriever: RetrieverProtocol | None = None) -> None:
        self._retriever = retriever

    def _get_retriever(self) -> RetrieverProtocol:
        if self._retriever is None:
            self._retriever = HybridRetriever()
        return self._retriever

    async def run(self, principal: Principal, args: BaseModel) -> dict[str, Any]:
        params = KnowledgeSearchArgs.model_validate(args)
        chunks = await self._get_retriever().search(
            params.query,
            principal,
            alpha=params.alpha,
            top_k=params.top_k,
            top_n=params.top_n,
            departments=params.departments,
            document_types=params.document_types,
            created_after=params.created_after,
            created_before=params.created_before,
            tags=params.tags,
            use_reranker=params.use_reranker,
        )
        return {
            "query": params.query,
            "count": len(chunks),
            "hits": [_serialize_chunk(chunk) for chunk in chunks],
        }
