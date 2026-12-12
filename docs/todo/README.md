# Master TODO - CB-Assist (Commercial Bank Enterprise Knowledge Assistant)

Work top to bottom. One task = one branch/PR-sized commit group. Tick boxes here when a task's acceptance criteria pass.
Priority: **P0** = must for POC, **P1** = should, **P2** = bonus / nice to have.

| # | Task | Priority | Rubric weight it feeds | Est. | Done |
|---|---|---|---|---|---|
| T00 | [Bootstrap, accounts, smoke test](T00-bootstrap.md) | P0 | Code quality | 1h | [x] |
| T01 | [Core: config, logging, errors, Gemini](T01-core.md) | P0 | Code quality, Async | 2h | [ ] |
| T02 | [Ingestion: chunk, embed, BM25, Pinecone](T02-ingestion.md) | P0 | RAG 15% | 3h | [ ] |
| T03 | [Auth, RBAC, token bucket](T03-auth-rbac-ratelimit.md) | P0 | RBAC 5%, Security | 2h | [ ] |
| T04 | [Hybrid retrieval + filters + rerank](T04-retrieval.md) | P0 | RAG 15% | 3h | [ ] |
| T05 | [Tool gateway, python analysis, MCP](T05-tools-mcp.md) | P0 (MCP P1) | Agent arch 20% | 4h | [ ] |
| T06 | [Security & guardrails](T06-security.md) | P0 | Security 10% | 3h | [ ] |
| T07 | [Memory](T07-memory.md) | P0 | Agent arch | 2.5h | [ ] |
| T08 | [LangGraph multi-agent graph](T08-langgraph.md) | P0 | Agent arch 20%, LangGraph 15% | 6h | [ ] |
| T09 | [RLM research agent](T09-rlm.md) | P0 | RLM 10% | 5h | [ ] |
| T10 | [Human-in-the-loop](T10-hitl.md) | P2 | Bonus | 1.5h | [ ] |
| T11 | [FastAPI + SSE](T11-api.md) | P0 | Async 5% | 3h | [ ] |
| T12 | [Streamlit + activity panel](T12-ui.md) | P0 | Explainability | 3h | [ ] |
| T13 | [LangSmith observability](T13-observability.md) | P0 | Observability 10% | 1.5h | [ ] |
| T14 | [Resilience & graceful degradation](T14-resilience.md) | P1 | Agent arch, Error handling | 3h | [ ] |
| T15 | [Eval, tests, feedback loop](T15-eval-feedback-tests.md) | P1 | Code quality | 3h | [ ] |
| T16 | [Docker Compose](T16-docker.md) | P2 | Bonus | 1.5h | [ ] |
| T17 | [Docs, diagram, demo](T17-docs-demo.md) | P0 | Documentation 5% | 3h | [ ] |

**Total ~ 50h.** If time is short (e.g. 2-3 days) cut in this order: T16 -> T10 -> reranker (T04) -> T15 LLM-judge -> MCP breadth. Never cut: T06, T08, T09, T12, T13, T17.

## Dependency graph
```mermaid
flowchart LR
  T00-->T01-->T02-->T04-->T05-->T08
  T01-->T03-->T04
  T01-->T07-->T08
  T05-->T06-->T08
  T08-->T09-->T11
  T08-->T11-->T12
  T08-->T13
  T05-->T10
  T11-->T10
  T08-->T14-->T15
  T11-->T16
  T15-->T17
  T16-->T17
```

## Vertical-slice milestones (demo-able at each stop)
| Milestone | After | You can demo |
|---|---|---|
| M1 "Search works" | T00-T04 | CLI hybrid search with RBAC filter |
| M2 "Agent works" | T05-T08 | Graph answers with citations, tools, memory in a notebook/CLI |
| M3 "System works" | T09, T11, T12, T13 | Streamlit end-to-end + LangSmith traces + RLM |
| M4 "Production-ish" | T10, T14-T17 | Failures, HITL, Docker, docs, video |

## Definition of Done (every task)
- [ ] Type hints + docstrings explaining *why*, not only *what*.
- [ ] Unit/integration test where listed.
- [ ] `ruff check` and `pytest -q` green.
- [ ] Logs are structured; no secrets/PII logged.
- [ ] Decision noted in `docs/DESIGN_DECISIONS.md` if non-obvious.
- [ ] Small, conventional commit (`feat:`, `fix:`, `test:`, `docs:`) - the evaluator reads your history.
