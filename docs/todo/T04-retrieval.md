# T04 - Hybrid retrieval, RBAC filters and reranking
**Goal:** `HybridRetriever.search()` returns attributed, access-filtered, reranked chunks with a score breakdown.  **Rubric:** RAG 15%  **Depends on:** T02, T03  **Est:** 3h

## Design
- Query: dense(query) * alpha, sparse(query) * (1-alpha) (`hybrid_score_norm`), default alpha 0.6; supervisor may choose alpha (0.3 for IDs like "INC-2026-137", 0.8 for conceptual).
- **Filter built server-side** in `filters.py`: `access_level $in allowed_levels(principal)` AND optional caller filters (department, document_type, created_ts range, tags). LLM-provided filters are *intersected*, never merged over the RBAC clause.
- Namespace fan-out with `asyncio.gather`, merge by score, dedupe by `doc_id#section`, take top-k (20) -> reranker -> top-n (6).
- Reranker (bonus): Gemini-flash listwise rerank returning ordered ids as JSON; fall back to hybrid order on failure.
- Every result carries `doc_id, title, section, dense_score, sparse_score (if available), fused_score, rerank_rank`.

## Checklist
- [ ] `filters.py` + unit tests (viewer never gets confidential/restricted clause).
- [ ] `hybrid.py` async search, fusion tests (alpha=1 -> dense only, alpha=0 -> sparse only).
- [ ] `reranker.py` with timeout + graceful fallback.
- [ ] Emit retrieval events: `retrieval.started`, `retrieval.completed(n_hits, namespaces, latency_ms)`.
- [ ] Vector DB failure raises `VectorDBError` (handled in T14).

## Acceptance
Viewer asking about INC-2026-118 gets zero hits from that doc; analyst gets it.

## Commit
`feat(retrieval): rbac-filtered hybrid search with reranker`
