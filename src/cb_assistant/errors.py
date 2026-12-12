"""Domain exception hierarchy for CB-Assist.

Why: every subsystem translates low-level SDK/network failures into typed `CBError`
subclasses carrying a stable machine `code`, a safe `user_message` (never leaking
stack traces or secrets), and a `retryable` hint for orchestration nodes.

Task: T01  (see docs/todo/T01-*.md)
"""

from __future__ import annotations


class CBError(Exception):
    """Base domain exception with machine code, user-safe message, and retry hint."""

    code: str = "cb_error"
    user_message: str = "An unexpected error occurred while processing your request."
    retryable: bool = False

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        user_message: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        if code is not None:
            self.code = code
        if user_message is not None:
            self.user_message = user_message
        if retryable is not None:
            self.retryable = retryable
        super().__init__(message if message is not None else self.user_message)


class LLMError(CBError):
    """Raised when an LLM invocation fails after retries and fallbacks."""

    code = "llm_error"
    user_message = "The AI model is temporarily unavailable. Please try again."
    retryable = True


class VectorDBError(CBError):
    """Raised when Pinecone or embedding operations fail."""

    code = "vector_db_error"
    user_message = "Knowledge base search is temporarily unavailable. Please try again."
    retryable = True


class MCPError(CBError):
    """Raised when an MCP tool call fails."""

    code = "mcp_error"
    user_message = "An enterprise tool failed to respond."
    retryable = True


class ToolTimeoutError(MCPError):
    """Raised when an enterprise tool call exceeds its configured timeout."""

    code = "tool_timeout"
    user_message = "An enterprise tool timed out. Please try again."
    retryable = True


class AuthzError(CBError):
    """Raised when authentication or authorization checks fail."""

    code = "authz_error"
    user_message = "You do not have permission to perform this action."
    retryable = False


class GuardrailViolation(CBError):
    """Raised when input or output guardrails reject content."""

    code = "guardrail_violation"
    user_message = "This request cannot be processed under security and safety policies."
    retryable = False


class RateLimited(CBError):
    """Raised when a caller exceeds their token-bucket rate limit."""

    code = "rate_limited"
    user_message = "Too many requests. Please wait before trying again."
    retryable = True

    def __init__(
        self,
        retry_after: float,
        message: str | None = None,
        *,
        user_message: str | None = None,
    ) -> None:
        self.retry_after = float(retry_after)
        super().__init__(
            message or f"Rate limit exceeded; retry after {self.retry_after:.2f}s",
            user_message=user_message,
        )


class InvalidRequest(CBError):
    """Raised when caller input fails domain validation."""

    code = "invalid_request"
    user_message = "The request is invalid. Please check your input and try again."
    retryable = False
