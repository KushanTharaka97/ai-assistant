"""Role -> permission matrix, allowed tools, max access level.

Why: single source of truth for authorization across FastAPI dependencies, retrieval
filters, and ToolGateway so role capabilities cannot drift across layers.

Task: T03  (see docs/todo/T03-*.md)
"""

from __future__ import annotations

from enum import StrEnum

from cb_assistant.domain import AccessLevel, Role


class Permission(StrEnum):
    """Capabilities governed by the RBAC role matrix."""

    CHAT = "chat"
    KNOWLEDGE_SEARCH = "knowledge_search"
    PYTHON_ANALYSIS = "python_analysis"
    MCP_TOOLS = "mcp_tools"
    RESEARCH = "research"
    ADMIN_TOOLS = "admin_tools"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.VIEWER: frozenset(
        {
            Permission.CHAT,
            Permission.KNOWLEDGE_SEARCH,
        }
    ),
    Role.ANALYST: frozenset(
        {
            Permission.CHAT,
            Permission.KNOWLEDGE_SEARCH,
            Permission.PYTHON_ANALYSIS,
            Permission.MCP_TOOLS,
            Permission.RESEARCH,
        }
    ),
    Role.ADMIN: frozenset(
        {
            Permission.CHAT,
            Permission.KNOWLEDGE_SEARCH,
            Permission.PYTHON_ANALYSIS,
            Permission.MCP_TOOLS,
            Permission.RESEARCH,
            Permission.ADMIN_TOOLS,
        }
    ),
}

ROLE_MAX_ACCESS_LEVEL: dict[Role, AccessLevel] = {
    Role.VIEWER: AccessLevel.INTERNAL,
    Role.ANALYST: AccessLevel.CONFIDENTIAL,
    Role.ADMIN: AccessLevel.RESTRICTED,
}

TOOL_PERMISSIONS: dict[str, Permission] = {
    "knowledge_search": Permission.KNOWLEDGE_SEARCH,
    "python_analysis": Permission.PYTHON_ANALYSIS,
    "research": Permission.RESEARCH,
    "reindex": Permission.ADMIN_TOOLS,
    "reindex_documents": Permission.ADMIN_TOOLS,
    "audit_log": Permission.ADMIN_TOOLS,
    "get_audit_log": Permission.ADMIN_TOOLS,
}

HITL_TOOLS: frozenset[str] = frozenset(
    {"reindex", "reindex_documents", "audit_log", "get_audit_log"}
)

_MCP_TOOL_PREFIXES = ("mcp:", "mcp_")


def max_access_level(role: Role) -> AccessLevel:
    """Return the highest document `AccessLevel` a `Role` may access."""
    return ROLE_MAX_ACCESS_LEVEL[role]


def has_permission(role: Role, permission: Permission) -> bool:
    """Return `True` if `role` holds `permission`."""
    return permission in ROLE_PERMISSIONS[role]


def required_permission_for_tool(tool: str) -> Permission | None:
    """Resolve the `Permission` required to invoke `tool`, or `None` if unknown."""
    normalized = tool.strip().lower()
    if not normalized:
        return None
    if normalized in TOOL_PERMISSIONS:
        return TOOL_PERMISSIONS[normalized]
    if normalized.startswith(_MCP_TOOL_PREFIXES):
        return Permission.MCP_TOOLS
    return None


def can_use_tool(role: Role, tool: str) -> bool:
    """Return `True` if `role` is permitted to execute `tool` (fail-closed on unknown tools)."""
    required = required_permission_for_tool(tool)
    if required is None:
        return False
    return has_permission(role, required)


def requires_hitl(tool: str) -> bool:
    """Return `True` if `tool` requires human-in-the-loop approval before execution."""
    return tool.strip().lower() in HITL_TOOLS
