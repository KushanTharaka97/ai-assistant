"""Enterprise MCP server package.

Task: T05  (see docs/todo/T05-*.md)
"""

from mcp_server.data_access import EnterpriseDataStore
from mcp_server.server import create_mcp_server, mcp

__all__ = ["EnterpriseDataStore", "create_mcp_server", "mcp"]
