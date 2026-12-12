# T09 - Recursive Language Model (RLM) research agent
**Goal:** Handle "summarise ALL payment outages last year + recurring root causes" WITHOUT stuffing documents in context.  **Rubric:** RLM 10%  **Depends on:** T04, T08  **Est:** 5h

## Concept mapping
| Assignment step | Implementation |
|---|---|
| Explore collections | `helpers.list_docs(filters)` returns **metadata only** (id, title, date, tags) - the "context" is a variable in the REPL, not in the prompt |
| Generate Python search plans | `planner.py`: Gemini writes a short Python program using only helper functions |
| Decompose large tasks | plan calls `batch(ids, size=RLM_BATCH_SIZE)` |
| Retrieve targeted sections | `helpers.get_sections(doc_id, ["Root Cause","Impact"])` (only needed headings) |
| Call sub-agents recursively | `helpers.sub_agent(task, doc_ids, depth+1)` -> `asyncio.gather` over batches; sub-agents may decompose further until `RLM_MAX_DEPTH` |
| Aggregate | `aggregator.py` merges batch findings, counts recurring `root_cause_category`, attaches doc_ids |

## Sandbox (`sandbox.py`) - security critical
- Parse with `ast`; allow only: assignments, loops, comprehensions, calls to whitelisted helper names, literals, f-strings. Reject imports, attribute access starting `_`, `exec/eval/open/__import__`, `while True` (loop iteration cap), async/await.
- Run with step/time limit; helper functions enforce RBAC filters (planner cannot widen access) and `RLMBudget` (depth, total sub-agent calls, wall-clock).
- Plan is logged and shown in the UI activity panel + LangSmith (explainability!).

## Example plan the LLM should produce
```python
docs = list_docs(document_type="incident", department="payments", since="last_12_months")
relevant = [d for d in docs if matches(d, "payment failure")]
findings = [sub_agent("Extract root cause category, impact, resolution", ids) for ids in batch([d.id for d in relevant], 4)]
result = aggregate(findings, group_by="root_cause_category")
```

## Checklist
- [x] `budget.py`, `helpers.py`, `sandbox.py` (+ escape tests), `planner.py`, `research_agent.py`, `aggregator.py`.
- [x] Batch analyzer returns Pydantic `BatchFinding{doc_id, root_cause_category, impact, resolution, evidence_quote}`.
- [x] Partial failure: if one batch fails, aggregate others and flag `incomplete=true` (T14).
- [x] Resolve "last year" using `ASSUMED_TODAY`.
- [x] Events: `rlm.plan_generated`, `rlm.batch_started/finished`, `rlm.aggregating`.
- [x] Golden test G04 (as-of 2026-12-12, window starts 2025-12-12): expect 7 payments incidents (INC-2025-142, 2026-018, 071, 093, 118, 137, 152) plus card-payment INC-2026-044 if the planner treats it as a payment failure. Recurring causes: certificate_expiry x3, connection_pool_exhaustion x2 (INC-2025-031 is OUTSIDE the window - proves date filtering). Singletons: DB failover stale connections, missing idempotency, third-party latency.

## Commit
`feat(rlm): recursive research agent with sandboxed python search plans`
