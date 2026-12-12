"""Depth, sub-agent call count, batch size, and wall-clock budgets for RLM research.

Why: recursive decomposition must have hard upper bounds so a planner or deeply nested
batch tree can never trigger unbounded LLM calls or hang a request.

Task: T09  (see docs/todo/T09-*.md)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from cb_assistant.config import Settings, get_settings
from cb_assistant.errors import CBError


class RLMBudgetExceeded(CBError):
    """Raised when an RLM run exceeds max depth, sub-agent call cap, or wall-clock timeout."""

    code = "rlm_budget_exceeded"
    user_message = "Research budget or time limit was reached; returning partial findings."
    retryable = False


@dataclass
class RLMBudget:
    """Mutable per-run budget tracker enforcing depth, sub-agent call, and timeout limits."""

    max_depth: int = 2
    max_subagent_calls: int = 12
    batch_size: int = 4
    timeout_seconds: float = 90.0
    subagent_calls: int = 0
    started_at: float = field(default_factory=time.monotonic)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RLMBudget:
        """Instantiate `RLMBudget` from `Settings` without reading `os.environ` directly."""
        cfg = settings if settings is not None else get_settings()
        return cls(
            max_depth=cfg.rlm_max_depth,
            max_subagent_calls=cfg.rlm_max_subagent_calls,
            batch_size=cfg.rlm_batch_size,
            timeout_seconds=cfg.rlm_timeout_seconds,
        )

    def elapsed_seconds(self) -> float:
        """Return wall-clock seconds elapsed since budget creation."""
        return time.monotonic() - self.started_at

    def remaining_seconds(self) -> float:
        """Return remaining wall-clock seconds (clamped at 0.0)."""
        return max(0.0, self.timeout_seconds - self.elapsed_seconds())

    def check_timeout(self) -> None:
        """Raise `RLMBudgetExceeded` if wall-clock timeout has elapsed."""
        if self.elapsed_seconds() > self.timeout_seconds:
            raise RLMBudgetExceeded(
                f"RLM wall-clock timeout exceeded ({self.timeout_seconds:.1f}s)."
            )

    def check_depth(self, depth: int) -> None:
        """Raise `RLMBudgetExceeded` if `depth` exceeds `max_depth`."""
        if depth > self.max_depth:
            raise RLMBudgetExceeded(
                f"RLM recursion depth {depth} exceeds max_depth={self.max_depth}."
            )

    def consume_subagent_call(self, depth: int) -> int:
        """Validate depth + timeout and reserve one sub-agent call slot."""
        self.check_timeout()
        self.check_depth(depth)
        if self.subagent_calls >= self.max_subagent_calls:
            raise RLMBudgetExceeded(
                f"RLM sub-agent call budget exhausted ({self.max_subagent_calls})."
            )
        self.subagent_calls += 1
        return self.subagent_calls
