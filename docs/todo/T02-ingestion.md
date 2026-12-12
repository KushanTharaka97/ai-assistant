# T02 - Ingestion: chunking, embeddings, BM25, Pinecone upsert
**Goal:** Index `data/documents` into Pinecone with hybrid vectors, namespaces and metadata.  **Rubric:** RAG Design 15%  **Depends on:** T01  **Est:** 3h

## Design decisions
- ONE serverless index, metric **dotproduct** (required for sparse-dense), dimension 768.
- Namespaces = document_type (`incident`, `policy`, `architecture`, `runbook`, `product_spec`, `meeting_notes`). Lets the supervisor target namespaces and keeps searches narrow. **BM25 is fitted ONCE on all chunks (global IDF), not per namespace** - T04 fans a query out over several namespaces and merges scores, so every namespace must use the same sparse encoder to keep scores comparable. Document this in the `sparse.py` docstring.
- Dense: `gemini-embedding-001`, `task_type=RETRIEVAL_DOCUMENT` for docs, `RETRIEVAL_QUERY` for queries, `output_dimensionality=768`, L2-normalize (truncated dims are not normalized).
- Sparse: `pinecone_text.sparse.BM25Encoder` fitted on ALL chunks; params saved to `.data/bm25_params.json`.
- Chunk by markdown heading (`## Root Cause`) so citations point to a *section* and the RLM can fetch "targeted sections".
- Vector id: `{doc_id}#{section_slug}`; metadata: `doc_id,title,section,department,document_type,access_level,created_date(ISO + created_ts int for range filters),tags,text`.
  Store `created_ts` as integer (Pinecone range filters need numbers).

## Checklist
- [ ] `models.py` Pydantic models.
- [ ] `chunking.py` heading-based splitter + max 1200 chars with overlap; keeps front matter metadata.
- [ ] `embeddings.py` async batching (<=100), tenacity retry on 429/5xx.
- [ ] `sparse.py` fit/save/load/encode.
- [ ] `pinecone_store.py` `ensure_index()`, `upsert(namespace, records)`, `query(...)`; wrap blocking SDK calls with `asyncio.to_thread` (or the `pinecone` async client `PineconeAsyncio`).
- [ ] `ingest.py` + `scripts/ingest.py --recreate --namespace-by document_type`.
- [ ] Print ingestion report: docs, chunks, per-namespace counts.
- [ ] Unit tests for chunking (section titles, no empty chunks).

## Acceptance
`make ingest` shows 30 docs -> N chunks across 6 namespaces; Pinecone console shows counts.

## Commit
`feat(retrieval): hybrid ingestion pipeline with namespaces and metadata`
