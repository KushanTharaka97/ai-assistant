# T10 - Human-in-the-loop approval (bonus)
**Goal:** Risky tools pause the graph until a human approves.  **Rubric:** Bonus  **Depends on:** T05, T08, T11  **Est:** 1.5h

## Design
`human_approval` node calls `interrupt({"tool":..., "args":..., "reason":...})`. Requires a checkpointer + stable `thread_id`. API `POST /chat/approve {thread_id, approve: bool, comment}` resumes with `Command(resume=...)`. Rejection routes to response with "action cancelled". Approval event is audited with approver id. Only Admin can approve; requester cannot approve own request in prod (document; allowed in demo).

## Checklist
- [x] `tools.base.risk_level` (`low|high`); gateway returns `needs_approval`.
- [x] Node + conditional edge from `tool_executor`.
- [ ] SSE event `approval.required`; UI shows Approve/Reject buttons. *(Graph node emits `approval.required`; API `POST /chat/approve` deferred to T11 and UI buttons deferred to T12.)*
- [x] Test: approve -> tool runs once; reject -> tool never runs; restart server between interrupt and resume still works (SQLite checkpoint).

## Commit
`feat(hitl): approval interrupt node for high-risk admin tools`
