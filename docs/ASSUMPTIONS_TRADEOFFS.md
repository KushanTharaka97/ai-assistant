# Assumptions and Trade-offs

## Key Assumptions
- **Synthetic enterprise corpus:** "Commercial Bank" is a fictional enterprise; all documents (`data/documents/`), MCP records (`data/mcp/`), and demo accounts (`data/users.json`) are synthetic.
- **Deterministic reference date:** Relative time expressions such as `"last year"` or `"last_12_months"` resolve against `ASSUMED_TODAY` (`2026-12-12`), so the 12-month window for G04 is `[2025-12-12, 2026-12-12]`.
- **Ordered RBAC hierarchy:** Document clearance is strictly ordered `public < internal < confidential < restricted`; `viewer <= internal`, `analyst <= confidential`, `admin <= restricted`.
- **Scale by architecture:** ~30 sample documents represent a production corpus of thousands; namespace partitioning, heading-aware chunking, bounded RLM batching, and rolling memory summaries are designed to scale cleanly.
- **Demo HITL self-approval:** In demo mode (`allow_self_approval=True`), a single Admin account can both trigger and approve a high-risk action; in production (`allow_self_approval=False`), separation of duties forbids self-approval.

## Honest Engineering Trade-offs
| Choice | Benefit | Limitation / Production Upgrade Path |
|---|---|---|
| **Hardcoded JSON users + HS256 JWT** (`auth/users.py`, `auth/jwt.py`) | Zero external IdP setup, fast & deterministic tests | Replace with enterprise OIDC/Keycloak + RS256 JWKS key rotation |
| **Plaintext demo passwords in `data/users.json`** | Convenient local evaluation (`verify_password` already supports `scrypt$` hashes) | Store only `scrypt$`/`argon2id` hashes in a managed identity store |
| **In-memory per-user token bucket** (`security/rate_limiter.py`) | Zero external dependencies, sub-millisecond async locks | Move buckets to Redis (`EVAL` Lua script) for multi-replica horizontal scaling |
| **SQLite checkpointer, memory & feedback stores** (`aiosqlite`) | Zero infra, resumable HITL across restarts, full FTS5 episodic search | Migrate to PostgreSQL (`AsyncPostgresSaver` + `pgvector`/FTS) for HA & concurrent writers |
| **BM25 encoder fitted offline on corpus** (`retrieval/sparse.py`) | Reproducible sparse vectors, fast local ingestion | Use incremental IDF refresh or Pinecone hosted sparse models on live corpus updates |
| **Mock enterprise MCP server** (`mcp_server/server.py`) | Demonstrates real MCP protocol + circuit breakers without live bank DBs | Connect MCP adapters to ServiceNow, Jira, CMDB, and HR directory APIs with mTLS |
| **Direct AST interpreter for RLM plans** (`agents/rlm/sandbox.py`) | Zero `eval`/`exec`, deterministic step/loop caps, fully inspectable plans | Add OS-level sandboxing (gVisor / Firecracker / ephemeral container) for untrusted multi-tenant workloads |
| **No token streaming from internal sub-agents** (`TAG_NOSTREAM`) | Keeps chat token stream clean (only final `response` tokens stream; internal progress goes via `ActivityEvent`) | Optional UI toggle to inspect live sub-agent reasoning tokens in debug mode |
| **Approximate token counter for working-memory trimming** (`trim_messages`) | Fast, zero-latency, works offline without tokenizer network calls | Use exact model tokenizer counts when tight context margins are critical |
