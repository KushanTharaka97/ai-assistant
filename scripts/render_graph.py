"""CLI: render the compiled CB-Assist LangGraph topology as a Mermaid diagram.

Why: produces an up-to-date architectural diagram directly from `build_graph()` via
`graph.get_graph().draw_mermaid()` without requiring any live API credentials.

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cb_assistant.agents.graph import GraphDependencies, build_graph
from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.registry import ToolRegistry


def render_mermaid() -> str:
    """Compile the graph with offline dummy dependencies and return its Mermaid source."""
    deps = GraphDependencies(
        gateway=ToolGateway(ToolRegistry()),
        memory_store=LongTermMemoryStore(":memory:"),
    )
    graph = build_graph(deps)
    return str(graph.get_graph().draw_mermaid())


def main() -> None:
    parser = argparse.ArgumentParser(description="Render CB-Assist LangGraph Mermaid diagram.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path (e.g. docs/diagrams/graph.mmd); prints to stdout if omitted.",
    )
    args = parser.parse_args()

    mermaid = render_mermaid()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(mermaid, encoding="utf-8")
    else:
        print(mermaid)


if __name__ == "__main__":
    main()
