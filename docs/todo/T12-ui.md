# T12 - Streamlit UI with Agent Activity Panel
**Goal:** Transparent chat: evaluator sees what the agent does in real time.  **Rubric:** feeds Agent Architecture / explainability  **Depends on:** T11  **Est:** 3h

## Layout
- Sidebar: login (3 demo users), role badge, session id, "New session", rate-limit status.
- Main column: chat history + streaming assistant message + citations expander + feedback buttons.
- Right column "Agent Activity Panel" (live): current state, active node, tool calls (name, args, status, ms), retrieval (namespaces, hits, scores), memory updates, validation results (pass/fail + reasons), RLM plan + batch progress, final-response status. Use `st.status` / `st.empty` containers updated per SSE event; keep a history expander per turn.

## Checklist
- [x] `api_client.py` with `httpx.AsyncClient.stream` + SSE parser; Streamlit runs async via `asyncio.run` inside the handler.
- [x] Persist `thread_id`, token, messages in `st.session_state`.
- [x] Render approval request with Approve/Reject buttons (T10).
- [x] Show friendly errors for 401/403/429/503 (show `retry_after`).
- [x] Verify multi-turn (G07 then G11). *(Verified offline via `CBAssistClient.stream_chat` + SQLite checkpointer; run `make api` + `make ui` for live browser check.)*

## Commit
`feat(ui): streamlit chat with live agent activity panel`
