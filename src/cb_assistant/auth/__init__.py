"""Authentication and authorization package.

Why: re-exports the canonical user store, HS256 JWT helpers, RBAC role matrix,
and FastAPI auth dependencies from one cohesive package boundary.

Task: T03  (see docs/todo/T03-*.md)
"""

from cb_assistant.auth.deps import (
    enforce_rate_limit,
    get_current_principal,
    require,
    require_permission,
)
from cb_assistant.auth.jwt import JWT_ALGORITHM, create_access_token, decode_access_token
from cb_assistant.auth.rbac import (
    HITL_TOOLS,
    ROLE_MAX_ACCESS_LEVEL,
    ROLE_PERMISSIONS,
    TOOL_PERMISSIONS,
    Permission,
    can_use_tool,
    has_permission,
    max_access_level,
    required_permission_for_tool,
    requires_hitl,
)
from cb_assistant.auth.users import (
    UserRecord,
    UserStore,
    authenticate_user,
    get_user_store,
    hash_password,
    verify_password,
)

__all__ = [
    "HITL_TOOLS",
    "JWT_ALGORITHM",
    "Permission",
    "ROLE_MAX_ACCESS_LEVEL",
    "ROLE_PERMISSIONS",
    "TOOL_PERMISSIONS",
    "UserRecord",
    "UserStore",
    "authenticate_user",
    "can_use_tool",
    "create_access_token",
    "decode_access_token",
    "enforce_rate_limit",
    "get_current_principal",
    "get_user_store",
    "has_permission",
    "hash_password",
    "max_access_level",
    "require",
    "require_permission",
    "required_permission_for_tool",
    "requires_hitl",
    "verify_password",
]
