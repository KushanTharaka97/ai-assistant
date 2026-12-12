"""Tool registry: register tools, list tools visible to a role.

Why: acts as the explicit allowlist for `ToolGateway` so only registered tools can ever
be invoked and agents only see tools their caller's `Role` is authorized to use.

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

from cb_assistant.auth.rbac import can_use_tool, has_permission
from cb_assistant.domain import Principal, Role
from cb_assistant.errors import InvalidRequest
from cb_assistant.tools.base import BaseTool


class ToolRegistry:
    """In-memory allowlist of `BaseTool` instances."""

    def __init__(self, tools: list[BaseTool] | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        if tools:
            for tool in tools:
                self.register(tool)

    def register(self, tool: BaseTool, *, replace: bool = False) -> None:
        """Register a tool by its normalized name."""
        key = tool.name.strip().lower()
        if not key:
            raise InvalidRequest("Tool name must not be empty.")
        if key in self._tools and not replace:
            raise InvalidRequest(f"Tool '{key}' is already registered.")
        self._tools[key] = tool

    def get(self, tool_name: str) -> BaseTool | None:
        """Return a registered tool by name, or `None` if not allowlisted."""
        return self._tools.get(tool_name.strip().lower())

    def names(self) -> list[str]:
        """Return sorted names of all registered tools."""
        return sorted(self._tools)

    def list_all(self) -> list[BaseTool]:
        """Return all registered tools in deterministic name order."""
        return [self._tools[name] for name in sorted(self._tools)]

    def list_for_role(self, role: Role) -> list[BaseTool]:
        """Return tools that `role` is authorized to execute."""
        return [
            tool
            for tool in self.list_all()
            if can_use_tool(role, tool.name) and has_permission(role, tool.required_permission)
        ]

    def list_for_principal(self, principal: Principal) -> list[BaseTool]:
        """Return tools visible to `principal` based solely on their JWT `Role`."""
        return self.list_for_role(principal.role)
