# Design Decisions

## 1. Model selection rationale (required by assignment)
- **Gemini 2.5 Flash (`GEMINI_FAST_MODEL`):** supervisor routing, rolling memory summarizer, listwise reranker, RLM planner, and RLM batch sub-agents — low latency and cost with strong deterministic JSON/structured output at `temperature=0.0`.
- **Gemini 2.5 Pro (`GEMINI_PRO_MODEL`):** final grounded response synthesis and optional faithfulness judging — higher reasoning quality where subtle policy misinterpretation or hallucinated citations are costly, with automatic `with_fallbacks([fast_model])` resilience in `llm/gemini.py`.
- **`gemini-embedding-001` @ 768d (`EMBEDDING_DIM=768`):** single-vendor alignment with task-specific embedding types (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`); Matryoshka truncation to 768d reduces Pinecone storage and query latency with minimal recall loss.
- *Live latency/cost note:* Record measured per-scenario latency/cost from LangSmith during the live demo run (G01 simple RAG, G04 RLM, G05 MCP tool).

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
- **Single `dotproduct` Pinecone index (`cb-knowledge`):** Pinecone hybrid search requires the `dotproduct` metric so dense (`alpha * dense`) and sparse (`(1 - alpha) * sparse`) vectors fuse natively in a single server-side query without a second index or client-side merge overhead.
- **`HYBRID_ALPHA = 0.6`:** Favors semantic dense recall (60%) for conceptual policy/architecture questions while retaining 40% BM25 lexical weight for exact banking identifiers (`INC-2026-118`, `POL-FRD-005`, `LankaQR`, `CEFT`, `SEV1`). Adjustable per query by the supervisor or via feedback-loop tuning.
- **Namespace per `document_type`:** Partitioning into `policy`, `incident`, `runbook`, `architecture`, `product_spec`, and `meeting_notes` namespaces enables targeted fan-out (`asyncio.gather`) when the supervisor narrows intent, cutting search latency and cross-type noise.
- **Heading-aware chunking (`retrieval/chunking.py`):** Splitting Markdown documents by `##`/`###` headings preserves complete clauses (e.g., `## Root Cause`, `## Impact`, `## Resolution`) with metadata attribution (`doc_id`, `title`, `section`, `access_level`, `created_ts`), improving both grounding and citation accuracy.
- **Listwise reranking (`retrieval/reranker.py`):** Reranking top-20 hybrid candidates down to top-6 via Gemini Flash improves precision@6 on multi-clause policy queries at ~150–300ms latency; gracefully falls back to hybrid order if reranking fails.
- **Mandatory RBAC filter (`retrieval/filters.py`):** Built strictly from `max_access_level(principal.role)` and intersected (`$and`) with any supervisor/user filters so LLM-suggested filters can never widen clearance.

## 4. Why a ToolGateway
- **Single security & observability choke point (`tools/gateway.py`):** Agents never import or call tool functions directly. Every tool call (`knowledge_search`, `python_analysis`, `mcp_*`, `reindex_documents`, `get_audit_log`) traverses one 8-step pipeline:
  1. Registry allowlist check (`ToolRegistry`).
  2. Fail-closed RBAC check against verified JWT `Principal.role`.
  3. Strict Pydantic v2 argument validation (`extra="forbid"`).
  4. High-risk HITL check (`requires_hitl` -> pauses via `human_approval` `interrupt()`).
  5. Per-tool `asyncio.timeout` enforcement (`ToolTimeoutError`).
  6. Execution with optional PII-redacted LangSmith `@traceable(run_type="tool")` span.
  7. Recursive untrusted output sanitization & `<untrusted_tool_output>` spotlighting.
  8. Append-only structured `AuditLogger` record (PII-scrubbed).
- Centralizing these controls prevents authorization drift across agents, guarantees uniform audit trails for compliance, and isolates LangGraph nodes from raw SDK/MCP exceptions.

## 5. Multi-agent state management and failure containment
- **State ownership & context isolation (`agents/state.py`):** Each node reads only the state slice it needs and returns only its owned state delta (no node may ever return or mutate `principal`):
  | State key | Written by | Read by | Notes |
  |---|---|---|---|
  | `principal` | API / caller only | all nodes | JSON-safe dict (`Principal.model_dump(mode="json")`), immutable in graph |
  | `query`, `blocked`, `block_message` | `input_guard`, `human_approval` | `load_memory`, `supervisor`, `retrieval`, `response` | PII-redacted query; `blocked=True` short-circuits to `response` |
  | `user_context`, `past_interactions` | `load_memory` | `supervisor`, `response` | JSON-safe dicts partitioned by `user_id` |
  | `summary` | `load_memory`, `memory_update` | `supervisor`, `response` | rolling summary when `messages > 3k` tokens |
  | `plan`, `route` | `supervisor` | router edges, `retrieval`, `tool_executor` | structured `SupervisorPlan` JSON (`retrieval \| research \| tool \| direct`) |
  | `evidence` | `retrieval`, `research`, `tool_executor` | `validator`, `response` | `dedupe_evidence` reducer deduplicates by `id` (keeps highest score) |
  | `tool_results`, `pending_hitl` | `tool_executor`, `human_approval` | `validator`, `response`, router edges | sanitized via `ToolGateway`; default `human_approval` fails closed until T10 |
  | `findings` | `research` | `validator`, `response` | includes `incomplete` flag |
  | `validation`, `retries` | `validator` | router edges, `supervisor`, `response` | bounded loop (`retries <= 2`); sets `degraded=True` when exhausted |
  | `errors` | any node | `failure_handler`, `response` | `append_errors` reducer; nodes catch `CBError` and convert to data |
  | `final_answer`, `citations`, `content_access_level` | `response` | `memory_update`, API | produced only after citation validation + `OutputGuard` |
- **Zero unregistered-type checkpoint warnings:** All structured state payloads are stored as JSON-safe dicts and validated into Pydantic v2 models at node boundaries, while `messages` remain LangChain `BaseMessage`s (`add_messages`).
- **Event streaming (`agents/events.py`):** Activity events (`ActivityEvent{ts, node, kind, status, detail}`) are never stored in checkpointed state; they are streamed live via `get_stream_writer()` (`stream_mode="custom"`). Internal planning LLM calls (`supervisor`) are tagged with `TAG_NOSTREAM` so `stream_mode="messages"` streams only `response` tokens.
- **Failure containment & bounded loops:** Every node catches domain and unexpected exceptions and records them in `errors` instead of crashing the graph. Validation retries are strictly bounded to `retries <= 2`, preventing infinite `validator -> supervisor` loops.


## 6. Evaluation & feedback loop (T15)
- **Automated offline evaluation (`scripts/run_eval.py`):** Evaluates `data/eval/golden_questions.jsonl` (G01–G12 across Viewer/Analyst/Admin, RBAC non-leakage on G08/G09, RLM G04, multi-turn G07->G11, HITL G12) and `data/eval/injection_prompts.jsonl` (I01–I10) offline by default, outputting a summary table and `.data/eval_report.json`, with opt-in `--mode live`, `--judge` (Gemini Pro faithfulness), and `--langsmith-dataset` upload.
- **Weekly low-rated answers loop (`feedback/store.py` + `--feedback-report`):** Thumbs-down ratings are stored in SQLite (with PII redacted) and linked to LangSmith `run_id`s. Weekly review clusters low-rated comments to tune:
  - **Retrieval (`HYBRID_ALPHA`):** When low-rated feedback cites missed exact IDs (`INC-2026-118`, `POL-FRD-005`) or specific policy numbers, lower `HYBRID_ALPHA` (e.g. `0.6 -> 0.5`) to increase BM25 lexical weight.
  - **Prompts & golden regression:** When feedback cites verbosity, missing citations, or tone drift, tighten `response.md` / `supervisor.md` and promote the anonymized query into `golden_questions.jsonl`.
