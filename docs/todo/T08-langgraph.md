# T08 - LangGraph multi-agent orchestration
**Goal:** The main StateGraph with specialised agents, validation loop and streaming events.  **Rubric:** Agent Architecture 20%, LangGraph 15%  **Depends on:** T04-T07  **Est:** 6h

## Graph
```
START -> input_guard -> load_memory -> supervisor --+--> retrieval ------+
                                                    +--> research (RLM) -+--> validator --(ok)--> response -> memory_update -> END
                                                    +--> tool_executor --+       |
                                                    +--> direct_answer           +--(retry<=2)--> supervisor (with critique)
                                      human_approval (interrupt) <-- tool_executor (risky tool)
any node error -> failure_handler -> response (degraded)
```

## State (`agents/state.py`)
`messages` (add_messages), `principal`, `summary`, `user_context`, `plan` (sub-tasks), `route`, `evidence: list[Evidence]` (reducer: dedupe), `tool_results`, `findings`, `validation`, `errors` (reducer: append), `retries`, `final_answer`, `events` (not stored; emitted via stream writer).

## Supervisor
Gemini-flash with structured output `{intent, sub_tasks[], route, namespaces[], filters, needs_tools[], alpha}`. Route options: `retrieval | research | tool | direct`. Rule: "payments outage trends / summarise ALL / recurring" -> `research`.

## Checklist
- [x] `state.py`, `events.py` (`ActivityEvent{ts, node, kind, status, detail}`), `graph.py`.
- [x] Nodes: input_guard, load_memory, supervisor, retrieval, tool_executor, validator, response, memory_update (research in T09, HITL in T10, failure_handler in T14).
- [x] Emit events at node enter/exit, tool call start/end, retrieval, memory, validation, final generation via `get_stream_writer()`.
- [x] Use `astream(stream_mode=["updates","messages","custom"])`: `updates` => active node, `messages` => token stream, `custom` => activity events.
- [x] Validator loop bounded (retries <= 2) to prevent infinite loops.
- [x] Context isolation: each agent gets only the state slice it needs (document in DESIGN_DECISIONS: state ownership table).
- [x] `scripts/render_graph.py` -> mermaid via `graph.get_graph().draw_mermaid()`.
- [x] Integration test with a fake chat model.

## Commit
`feat(agents): langgraph supervisor/retrieval/tool/validator/response graph`
