# T11 - FastAPI service with SSE streaming
**Goal:** Async API exposing auth, chat stream, approval, search, feedback, admin, health.  **Rubric:** Async 5%, Code Quality 5%  **Depends on:** T03, T08  **Est:** 3h

## Endpoints
| Method | Path | Role |
|---|---|---|
| POST | /auth/login | public |
| GET | /auth/me | any |
| POST | /chat/stream (SSE) | viewer+ |
| POST | /chat/approve | admin |
| POST | /search | viewer+ |
| POST | /feedback | any |
| POST | /admin/reindex, GET /admin/audit | admin |
| GET | /health, /ready | public (ready reports degraded dependencies) |

## SSE contract
Events: `activity` (ActivityEvent JSON), `token` (partial answer text), `citations`, `approval_required`, `error`, `done`. Heartbeat comment every 15s. Client disconnect cancels the graph task.

## Checklist
- [x] Lifespan creates shared clients (Pinecone, MCP, graph, checkpointer) and closes them.
- [x] Middleware: request_id, access log, global exception handlers mapping `CBError` -> HTTP + safe message.
- [x] Rate limiter dependency before the graph runs.
- [x] Pass LangSmith config: `config={"configurable":{"thread_id":...}, "metadata":{user_id, role}, "tags":[role]}`.
- [x] Integration test with `httpx.AsyncClient` + SSE parsing.

## Commit
`feat(api): async fastapi with sse streaming, auth, rate limiting, health`
