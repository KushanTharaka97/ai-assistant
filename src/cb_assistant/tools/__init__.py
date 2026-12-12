"""Tool package exposing the ToolGateway, ToolRegistry, and built-in enterprise tools.

Task: T05  (see docs/todo/T05-*.md)
"""

from cb_assistant.observability.audit import AuditLogger
from cb_assistant.tools.admin_tools import GetAuditLogTool, ReindexDocumentsTool
from cb_assistant.tools.base import (
    BaseTool,
    ToolResult,
    ToolRisk,
    sanitize_text,
    sanitize_tool_output,
    wrap_untrusted_output,
)
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.knowledge_search import KnowledgeSearchTool, RetrieverProtocol
from cb_assistant.tools.mcp_client import (
    CircuitBreaker,
    CircuitState,
    MCPClientWrapper,
    MCPEmployeeLookupTool,
    MCPIncidentRecordsTool,
    MCPServiceCatalogTool,
)
from cb_assistant.tools.python_analysis import PythonAnalysisTool, validate_python_ast
from cb_assistant.tools.registry import ToolRegistry


def create_default_registry(
    *,
    retriever: RetrieverProtocol | None = None,
    mcp_client: MCPClientWrapper | None = None,
    audit_logger: AuditLogger | None = None,
) -> ToolRegistry:
    """Build a `ToolRegistry` populated with all standard CB-Assist tools."""
    audit = audit_logger or AuditLogger()
    client = mcp_client or MCPClientWrapper()
    return ToolRegistry(
        [
            KnowledgeSearchTool(retriever=retriever),
            PythonAnalysisTool(),
            MCPEmployeeLookupTool(client=client),
            MCPServiceCatalogTool(client=client),
            MCPIncidentRecordsTool(client=client),
            ReindexDocumentsTool(),
            GetAuditLogTool(audit_logger=audit),
        ]
    )


__all__ = [
    "BaseTool",
    "CircuitBreaker",
    "CircuitState",
    "GetAuditLogTool",
    "KnowledgeSearchTool",
    "MCPClientWrapper",
    "MCPEmployeeLookupTool",
    "MCPIncidentRecordsTool",
    "MCPServiceCatalogTool",
    "PythonAnalysisTool",
    "ReindexDocumentsTool",
    "ToolGateway",
    "ToolRegistry",
    "ToolResult",
    "ToolRisk",
    "create_default_registry",
    "sanitize_text",
    "sanitize_tool_output",
    "validate_python_ast",
    "wrap_untrusted_output",
]
