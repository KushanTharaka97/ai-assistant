# T13 - Observability: LangSmith + structured logs + audit
**Goal:** Evaluator can open LangSmith and inspect everything.  **Rubric:** Observability 10% (mandatory)  **Depends on:** T08  **Est:** 1.5h

## Checklist
- [x] Env: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT=cb-ai-assistant` (LangGraph + LangChain auto-trace).
- [x] Trace every conversation: pass `thread_id` in metadata so LangSmith groups turns into a Thread (`metadata.thread_id`).
- [x] `@traceable(run_type="retriever")` on `HybridRetriever.search` (returns documents format); `@traceable(run_type="tool")` on `ToolGateway.execute`; `@traceable(name="rlm_plan")`, sandbox execution, guardrail checks as `chain` runs.
- [x] Metadata/tags: `user_id`, `role`, `route`, `guardrail_outcome`, `app_env`.
- [x] Redact PII from traces (hide inputs on guard nodes; use `LANGSMITH_HIDE_INPUTS` only if necessary).
- [x] Feedback: attach thumbs rating with `client.create_feedback(run_id, key="user_score", score=...)`.
- [ ] Save 5 shareable trace links for the demo: simple RAG, multi-turn, MCP tool, RLM (G04), blocked injection (I01), RBAC denial (G08). *(Deferred to live demo / T17 pass under offline unit-test policy.)*

## Commit
`feat(observability): langsmith tracing across graph, tools, retrieval and rlm`
