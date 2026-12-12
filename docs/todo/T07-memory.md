# T07 - Conversational and long-term memory
**Goal:** Memory survives turns within a session; some knowledge survives sessions.  **Rubric:** Agent Architecture 20% (+ bonus: long-term memory)  **Depends on:** T01  **Est:** 2.5h

## Design (explain in docs/DESIGN_DECISIONS.md)
| Layer | What | Where | Why |
|---|---|---|---|
| Working memory | last N messages (token-trimmed) | LangGraph state + `AsyncSqliteSaver` keyed by `thread_id` | multi-turn + resumable (also required by HITL `interrupt`) |
| Session summary | rolling summary of older turns | state field `summary` | bounds prompt size, keeps early context |
| User context | name, role, dept, preferred detail level, topics of interest | long-term store (SQLite/LangGraph Store), key = user_id | personalisation across sessions |
| Episodic | past (question, answer-summary, doc_ids) | same store; keyword/embedding lookup | "relevant historical interactions" |
Security: memory is partitioned by `user_id`; never store content above the user's access level or raw PII; memory never overrides role.

## Checklist
- [ ] `short_term.py` checkpointer factory + trimming (`trim_messages`).
- [ ] `summarizer.py` summarise when > 3k tokens.
- [ ] `long_term.py` store with `get_user_context`, `add_interaction`, `search_interactions(query, k)`.
- [ ] `load_memory` and `memory_update` nodes emitting `memory.loaded` / `memory.updated` events.
- [ ] Test: turn 2 "what did the review decide about it?" resolves "it" using turn 1.

## Commit
`feat(memory): checkpointed session memory, rolling summary, long-term user store`
