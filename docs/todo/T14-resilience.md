# T14 - Error handling and graceful degradation
**Goal:** Demonstrate handling of LLM, Vector DB, MCP, timeout and invalid-request failures; contain cascading failures ("butterfly effect").  **Rubric:** Agent Architecture 20%, Async 5%  **Depends on:** T05, T08  **Est:** 3h

## Failure matrix
| Failure | Detection | Handling | User sees |
|---|---|---|---|
| Gemini 429/5xx/timeout | exception from model | tenacity backoff (3x, jitter) -> fallback to flash -> failure_handler | "I'm having trouble reasoning right now, try again" + any retrieved sources |
| Gemini bad structured output | Pydantic validation error | 1 repair retry -> default route `retrieval` | transparent |
| Pinecone down | `VectorDBError` | retry -> circuit breaker -> local BM25 cache fallback (optional) or "knowledge search unavailable" | degraded banner |
| MCP down | `MCPError` | breaker open, skip tool, continue with docs-only answer, note limitation | "Live directory unavailable" |
| Tool timeout | `asyncio.timeout` | `ToolTimeoutError` recorded in state.errors | partial answer |
| RLM batch fails | exception in gather | `return_exceptions=True`, aggregate remainder, `incomplete=true` | "Based on 5 of 6 reports" |
| Invalid request | Pydantic/input guard | 422 / polite refusal | message |

## Butterfly-effect controls (document!)
- Errors are *data in state* (`errors` reducer), not exceptions that kill the graph.
- Each node validates its inputs; failed upstream data is marked `degraded` and downstream nodes lower confidence rather than hallucinating.
- Bounded retries, bounded recursion, per-node timeouts; the validator is the only node allowed to loop back.

## Checklist
- [x] `failure_handler.py`, circuit breaker utility, retry decorators.
- [x] Fault-injection switches via env (`FAIL_LLM=1`, `FAIL_PINECONE=1`, `FAIL_MCP=1`) for the demo.
- [x] `tests/integration/test_failure_modes.py` for each row.

## Commit
`feat(resilience): graceful degradation, circuit breakers, fault injection`
