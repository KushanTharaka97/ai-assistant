# Design Decisions (fill in as you build)

## 1. Model selection rationale (required by assignment)
- Gemini 2.5 Flash: supervisor routing, validator, reranker, RLM batch sub-agents -> low latency/cost, good structured output.
- Gemini 2.5 Pro: final synthesis and RLM aggregation -> higher reasoning quality where wrong answers are costly.
- gemini-embedding-001 @ 768d: same vendor; truncated dims reduce storage/latency with small recall loss.
- TODO: record measured latency/cost per scenario from LangSmith.

## 2. Memory design (required by assignment)
- **4-layer architecture:**
  1. *Working memory (`short_term.py`):* LangGraph `AsyncSqliteSaver` keyed by `thread_id` (`CHECKPOINT_DB`) persists turn state across requests and enables HITL `interrupt` resumes. Messages passed to LLMs are bounded with `langchain_core.messages.trim_messages` (`token_counter="approximate"`, `strategy="last"`, default 2,000-token working window) keeping system instructions and the latest turns.
  2. *Session summary (`summarizer.py`):* When conversation messages exceed **3,000 tokens**, `maybe_summarize_messages` folds older turns (everything before the most recent 4 messages) into a rolling `summary` field via Gemini Flash (`get_chat_model("fast")`) and emits `RemoveMessage` deltas so checkpointed state stays bounded while retaining early decisions and pronoun referents.
  3. *User context (`long_term.py`):* Async SQLite (`MEMORY_DB`, `user_context` table) keyed strictly by `user_id` stores name, informational role/department, preferred detail level (`concise | standard | detailed`), and topics of interest across sessions.
  4. *Episodic interactions (`long_term.py`):* Same SQLite DB (`interactions` + FTS5 `interactions_fts` virtual table with tokenized keyword-overlap fallback) stores `(question, answer_summary, doc_ids, max_access_level)` per `user_id` for fast, deterministic cross-session retrieval (`search_interactions(user_id, query, k)`).
- **Security & partitioning:**
  - Every long-term SQL query is partitioned by `user_id`; cross-user reads are structurally impossible.
  - **Never stored:** raw PII (card PANs, Sri Lankan NICs, account numbers/IBANs, emails, phone numbers) is redacted via `cb_assistant.security.pii.redact_pii` before summarization and before any SQLite write; content above the verified JWT `Principal`'s `AccessLevel` is rejected with `AuthzError` on write and filtered on read (protecting against role downgrades).
  - **Role authority:** stored `UserContext.role` is descriptive only; `load_memory` never mutates `state["principal"]`, so memory can never escalate or override JWT-verified RBAC.
- **Event streaming:** `load_memory` and `memory_update` return only JSON-safe state deltas (never `state["events"]`) and emit `{ts, node, kind, status, detail}` events (`memory.loaded` / `memory.updated`) via LangGraph's `get_stream_writer()` + `structlog`.

## 3. Retrieval design
- TODO: why dotproduct single index, alpha value and how chosen, namespace per document_type, chunk-by-heading, rerank trade-off.

## 4. Why a ToolGateway
- TODO: single choke point for authz/validation/timeouts/audit; agents never hold tool functions.

## 5. Multi-agent state management and failure containment
- TODO: state ownership table (see ARCHITECTURE.md section 6), errors-as-data, bounded loops.
