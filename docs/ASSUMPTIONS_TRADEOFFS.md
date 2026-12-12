# Assumptions and Trade-offs (extend while building; present in the demo)

## Assumptions
- Bot owner is a fictional "Commercial Bank"; all data is synthetic.
- "Last year" = 12 months before `ASSUMED_TODAY` (2026-12-12).
- Access levels: public < internal < confidential < restricted; viewer<=internal, analyst<=confidential, admin=all.
- ~30 docs are a stand-in for thousands; design (namespaces, batching, RLM) is what scales.

## Trade-offs
| Choice | Benefit | Cost / production alternative |
|---|---|---|
| Hardcoded users + JWT | fast, testable | Keycloak/OIDC |
| In-memory token bucket | simple | Redis-backed for multi-instance |
| SQLite checkpointer | zero infra | Postgres checkpointer |
| BM25 fitted offline | simple | incremental IDF refresh / Pinecone sparse model |
| Restricted-AST plan sandbox | explainable & safe | container/gVisor isolation |
| Plaintext demo passwords | demo convenience | hashed (scrypt/argon2) |
