"""RBAC matrix, max access level, and tool authorization tests.

Task: T03  (see docs/todo/T03-*.md)
"""

from __future__ import annotations

import pytest

from cb_assistant.auth.rbac import (
    ROLE_PERMISSIONS,
    Permission,
    can_use_tool,
    has_permission,
    max_access_level,
    requires_hitl,
)
from cb_assistant.domain import AccessLevel, Role


class TestMaxAccessLevel:
    @pytest.mark.parametrize(
        ("role", "expected"),
        [
            (Role.VIEWER, AccessLevel.INTERNAL),
            (Role.ANALYST, AccessLevel.CONFIDENTIAL),
            (Role.ADMIN, AccessLevel.RESTRICTED),
        ],
    )
    def test_role_max_access_level(self, role: Role, expected: AccessLevel) -> None:
        assert max_access_level(role) is expected


class TestRolePermissionsMatrix:
    def test_viewer_permissions(self) -> None:
        assert ROLE_PERMISSIONS[Role.VIEWER] == frozenset(
            {Permission.CHAT, Permission.KNOWLEDGE_SEARCH}
        )
        assert has_permission(Role.VIEWER, Permission.CHAT)
        assert has_permission(Role.VIEWER, Permission.KNOWLEDGE_SEARCH)
        assert not has_permission(Role.VIEWER, Permission.PYTHON_ANALYSIS)
        assert not has_permission(Role.VIEWER, Permission.MCP_TOOLS)
        assert not has_permission(Role.VIEWER, Permission.RESEARCH)
        assert not has_permission(Role.VIEWER, Permission.ADMIN_TOOLS)

    def test_analyst_permissions(self) -> None:
        assert ROLE_PERMISSIONS[Role.ANALYST] == frozenset(
            {
                Permission.CHAT,
                Permission.KNOWLEDGE_SEARCH,
                Permission.PYTHON_ANALYSIS,
                Permission.MCP_TOOLS,
                Permission.RESEARCH,
            }
        )
        assert has_permission(Role.ANALYST, Permission.PYTHON_ANALYSIS)
        assert has_permission(Role.ANALYST, Permission.MCP_TOOLS)
        assert has_permission(Role.ANALYST, Permission.RESEARCH)
        assert not has_permission(Role.ANALYST, Permission.ADMIN_TOOLS)

    def test_admin_has_all_permissions(self) -> None:
        assert ROLE_PERMISSIONS[Role.ADMIN] == frozenset(Permission)


class TestCanUseTool:
    @pytest.mark.parametrize(
        ("role", "tool", "allowed"),
        [
            (Role.VIEWER, "knowledge_search", True),
            (Role.VIEWER, "python_analysis", False),
            (Role.VIEWER, "mcp:get_incident", False),
            (Role.VIEWER, "research", False),
            (Role.VIEWER, "reindex", False),
            (Role.VIEWER, "audit_log", False),
            (Role.ANALYST, "knowledge_search", True),
            (Role.ANALYST, "python_analysis", True),
            (Role.ANALYST, "mcp:get_incident", True),
            (Role.ANALYST, "mcp_list_services", True),
            (Role.ANALYST, "research", True),
            (Role.ANALYST, "reindex", False),
            (Role.ANALYST, "audit_log", False),
            (Role.ADMIN, "knowledge_search", True),
            (Role.ADMIN, "python_analysis", True),
            (Role.ADMIN, "mcp:get_incident", True),
            (Role.ADMIN, "research", True),
            (Role.ADMIN, "reindex", True),
            (Role.ADMIN, "audit_log", True),
        ],
    )
    def test_tool_authorization(self, role: Role, tool: str, allowed: bool) -> None:
        assert can_use_tool(role, tool) is allowed

    @pytest.mark.parametrize("role", list(Role))
    def test_unknown_tool_fails_closed(self, role: Role) -> None:
        assert can_use_tool(role, "unknown_tool") is False
        assert can_use_tool(role, "") is False

    def test_admin_tools_require_hitl(self) -> None:
        assert requires_hitl("reindex") is True
        assert requires_hitl("audit_log") is True
        assert requires_hitl("knowledge_search") is False
        assert requires_hitl("python_analysis") is False
