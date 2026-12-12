# T03 - Authentication, RBAC and Token Bucket rate limiting
**Goal:** Option A (hardcoded users) with JWT; enforce roles everywhere.  **Rubric:** RBAC 5%, Security 10%  **Depends on:** T01  **Est:** 2h

## Role matrix (single source: `auth/rbac.py`)
| Capability | Viewer | Analyst | Admin |
|---|---|---|---|
| chat, knowledge_search | yes | yes | yes |
| python_analysis, MCP tools | no | yes | yes |
| research (RLM) | no | yes | yes |
| admin tools (reindex, audit log) | no | no | yes (HITL) |
| max AccessLevel | internal | confidential | restricted |

## Checklist
- [ ] `users.py` load `data/users.json`; constant-time password compare; TODO hash with `hashlib.scrypt`.
- [ ] `jwt.py` HS256, claims `sub, role, dept, exp`.
- [ ] `rbac.py` `Permission` enum, `ROLE_PERMISSIONS`, `max_access_level(role)`, `can_use_tool(role, tool)`.
- [ ] `deps.py` FastAPI deps `get_current_principal`, `require(Permission.X)`; 401 vs 403 semantics.
- [ ] `rate_limiter.py` async token bucket: `capacity`, `refill_rate`, `asyncio.Lock` per user, monotonic clock, returns `retry_after`. Per-role thresholds from settings. Respond HTTP 429 + `Retry-After`, and emit a UI-friendly event.
- [ ] Unit tests: burst allowed then blocked, refill after wait, user isolation, role-specific limits.

## Key principle
Role comes ONLY from the verified JWT. It is placed in graph state by the API layer; LLM output can never change it.

## Commit
`feat(auth): jwt login, role matrix, per-user token bucket limiter`
