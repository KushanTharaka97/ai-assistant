# T01 - Core: config, logging, errors, domain, Gemini factory
**Goal:** Foundations every other module imports.  **Rubric:** Code Quality 5%, Async 5%  **Depends on:** T00  **Est:** 2h

## Files
`config.py`, `logging.py`, `errors.py`, `domain.py`, `llm/gemini.py`

## Checklist
- [x] `Settings(BaseSettings)` with every var in `.env.example`; `get_settings()` cached; parse `RATE_LIMIT_*="capacity,refill"` into a model.
- [x] `structlog` JSON logs; context vars `request_id`, `user_id`, `thread_id`; never log secrets or raw PII.
- [x] Exceptions: `CBError` base with `code`, `user_message`, `retryable`. Subclasses: `LLMError`, `VectorDBError`, `MCPError`, `ToolTimeoutError`, `AuthzError`, `GuardrailViolation`, `RateLimited(retry_after)`, `InvalidRequest`.
- [x] `domain.py`: `Role(viewer|analyst|admin)`, `AccessLevel(public<internal<confidential<restricted)` with ordering, `Principal(user_id, role, department)`, `Citation(doc_id, title, section, score)`.
- [x] `get_chat_model(kind="fast"|"pro")` using `ChatGoogleGenerativeAI`, temperature 0 for routing, `.with_retry()` and `.with_fallbacks([fast])` when pro fails.
- [x] Unit tests for settings parsing and AccessLevel ordering.

## Acceptance
Importing any module has no side effects; `LLMError` raised on forced failure with a user-safe message.

## Commit
`feat(core): settings, structured logging, error hierarchy, gemini factory`
