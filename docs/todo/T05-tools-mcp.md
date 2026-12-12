# T05 - Tool layer: gateway, knowledge search, Python analysis, MCP, admin tools
**Goal:** Every tool call flows through one audited, authorized, validated, time-limited gateway.  **Rubric:** Agent Architecture 20%, Security 10%, Async 5%  **Depends on:** T03, T04  **Est:** 4h

## Design
`ToolGateway.execute(principal, tool_name, args)`:
1. tool exists in registry (allowlist) 2. role has permission 3. Pydantic-validate args 4. risk check (HITL needed?) 5. `asyncio.timeout(TOOL_TIMEOUT)` 6. execute 7. validate/sanitize output 8. audit log + LangSmith span. Agents NEVER call tool functions directly.

## Tools
| Tool | Permission | Notes |
|---|---|---|
| `knowledge_search` | viewer+ | wraps HybridRetriever |
| `python_analysis` | analyst+ | AST-restricted; allowed: `pandas`, `statistics`, `math`, `json`; no imports/attrs like `__`, no open/exec/eval; 5s CPU limit via subprocess; input = rows from prior tool results |
| `mcp_employee_lookup`, `mcp_service_catalog`, `mcp_incident_records` | analyst+ | via MCP client |
| `reindex_documents`, `get_audit_log` | admin + HITL | |

## MCP server (not high priority; keep it small, ~1h)
- `mcp_server/server.py` uses `FastMCP("enterprise-data")`; transport `streamable-http` on :8001 (stdio fallback).
- Tools: `search_employees(name|department)`, `get_service(name)`, `list_incidents(service?, severity?, since?)`.
- Client: `langchain_mcp_adapters.client.MultiServerMCPClient`; wrap with timeout, 2 retries, circuit breaker (open after 3 failures for 30s).

## Checklist
- [ ] `base.py`, `registry.py`, `gateway.py` + tests (unauthorized, bad params, timeout).
- [ ] `knowledge_search.py`, `python_analysis.py` (+ sandbox tests incl. escape attempts).
- [ ] MCP server + `mcp_client.py`; manual test with `mcp dev` or MCP Inspector.
- [ ] `admin_tools.py` (reindex stub that calls ingestion).
- [ ] Audit log writer (`observability/audit.py`).

## Commit
`feat(tools): tool gateway with rbac, validation, timeouts; mcp server and client`
