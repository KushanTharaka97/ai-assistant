"""BaseTool contract: name, args schema, required permission, timeout, risk level.

Why: defines a uniform typed interface for every tool registered behind `ToolGateway`,
along with output sanitization and untrusted-data framing so retrieved/tool outputs are
never treated as instructions by downstream LLMs.

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.auth.rbac import Permission
from cb_assistant.domain import Principal

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_DELIMITER_TAG_RE = re.compile(
    r"</?untrusted_tool_output\b[^>]*>|<\|[^|]{1,64}\|>",
    re.IGNORECASE,
)


class ToolRisk(StrEnum):
    """Risk tier for a tool; high-risk tools require HITL approval."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ToolResult(BaseModel):
    """Validated, sanitized tool execution result returned by `ToolGateway`."""

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(min_length=1)
    ok: bool = True
    data: Any = None
    untrusted_text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


def sanitize_text(text: str, *, max_chars: int = 20_000) -> str:
    """Strip control characters and prompt-boundary spoofing tags from untrusted text."""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = _DELIMITER_TAG_RE.sub("[filtered]", cleaned)
    if len(cleaned) > max_chars:
        return f"{cleaned[:max_chars]}\n...[truncated]"
    return cleaned


def sanitize_tool_output(value: Any, *, max_chars: int = 20_000) -> Any:
    """Recursively sanitize untrusted tool output values before returning to callers."""
    if isinstance(value, str):
        return sanitize_text(value, max_chars=max_chars)
    if isinstance(value, BaseModel):
        return sanitize_tool_output(value.model_dump(mode="json"), max_chars=max_chars)
    if isinstance(value, Mapping):
        return {
            sanitize_text(str(k), max_chars=256): sanitize_tool_output(v, max_chars=max_chars)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_tool_output(item, max_chars=max_chars) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return sanitize_text(str(value), max_chars=max_chars)


def wrap_untrusted_output(tool_name: str, payload: Any, *, max_chars: int = 20_000) -> str:
    """Wrap sanitized tool output in explicit untrusted-data boundaries for LLM prompts."""
    if isinstance(payload, str):
        body = sanitize_text(payload, max_chars=max_chars)
    else:
        serialized = json.dumps(payload, ensure_ascii=False, default=str)
        body = sanitize_text(serialized, max_chars=max_chars)
    safe_name = re.sub(r"[^a-zA-Z0-9_.:-]", "_", tool_name)
    return f'<untrusted_tool_output tool="{safe_name}">\n{body}\n</untrusted_tool_output>'


class BaseTool(ABC):
    """Abstract contract for all tools executed through `ToolGateway`."""

    name: ClassVar[str]
    description: ClassVar[str]
    args_schema: ClassVar[type[BaseModel]]
    required_permission: ClassVar[Permission]
    risk_level: ClassVar[ToolRisk] = ToolRisk.LOW
    requires_hitl: ClassVar[bool] = False
    timeout_seconds: ClassVar[float | None] = None

    @abstractmethod
    async def run(self, principal: Principal, args: BaseModel) -> Any:
        """Execute the tool with validated arguments and verified `Principal`."""
