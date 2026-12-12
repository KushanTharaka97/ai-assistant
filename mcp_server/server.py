"""FastMCP server exposing employee directory, service catalog, incident records tools.

Why: simulates Commercial Bank's internal enterprise systems over MCP (`streamable-http`
on port 8001, with `stdio` fallback for local MCP Inspector / `mcp dev` workflows).

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from mcp_server.data_access import DEFAULT_MCP_DATA_DIR, EnterpriseDataStore


def create_mcp_server(
    *,
    data_dir: Path = DEFAULT_MCP_DATA_DIR,
    host: str = "127.0.0.1",
    port: int = 8001,
) -> FastMCP:
    """Create and configure the `enterprise-data` FastMCP server."""
    store = EnterpriseDataStore(data_dir=data_dir)
    server = FastMCP(
        "enterprise-data",
        host=host,
        port=port,
        streamable_http_path="/mcp",
    )

    @server.tool()
    def search_employees(
        name: str | None = None,
        department: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search the Commercial Bank employee directory by name and/or department."""
        return store.search_employees(name=name, department=department)

    @server.tool()
    def get_service(name: str) -> dict[str, Any]:
        """Look up a service in the enterprise service catalog by name."""
        service = store.get_service(name)
        if service is None:
            return {"found": False, "service": None}
        return {"found": True, "service": service}

    @server.tool()
    def list_incidents(
        service: str | None = None,
        severity: str | None = None,
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        """List enterprise incident records filtered by service, severity, and/or ISO date."""
        return store.list_incidents(service=service, severity=severity, since=since)

    return server


mcp = create_mcp_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Commercial Bank Enterprise MCP Server")
    parser.add_argument(
        "--transport",
        choices=("streamable-http", "stdio"),
        default="streamable-http",
        help="MCP transport to run (default: streamable-http on :8001)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    server = create_mcp_server(host=args.host, port=args.port)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
