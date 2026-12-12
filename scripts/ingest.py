"""CLI: index data/documents into Pinecone namespaces.

Why: provides a reproducible command (`scripts/ingest.py --recreate --namespace-by document_type`)
for indexing the corpus with global BM25 and dense Gemini embeddings and printing the
per-namespace ingestion report.

Task: T02  (see docs/todo/T02-*.md)
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from cb_assistant.retrieval.ingest import (
    DEFAULT_DOCS_DIR,
    NamespaceStrategy,
    format_ingestion_report,
    ingest_documents,
)
from cb_assistant.retrieval.sparse import DEFAULT_BM25_PARAMS_PATH


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for corpus ingestion."""
    parser = argparse.ArgumentParser(
        description="Index data/documents into Pinecone with hybrid dense+sparse vectors."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DEFAULT_DOCS_DIR,
        help="Directory containing markdown documents (default: data/documents).",
    )
    parser.add_argument(
        "--bm25-path",
        type=Path,
        default=DEFAULT_BM25_PARAMS_PATH,
        help="Path to save fitted global BM25 parameters (default: .data/bm25_params.json).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the Pinecone index before upserting.",
    )
    parser.add_argument(
        "--namespace-by",
        choices=("document_type", "department", "default"),
        default="document_type",
        help="Metadata field used to partition Pinecone namespaces (default: document_type).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=1200,
        help="Maximum characters per chunk (default: 1200).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=150,
        help="Character overlap when splitting long sections (default: 150).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run async ingestion, and print the report."""
    args = build_parser().parse_args(argv)
    namespace_by: NamespaceStrategy = args.namespace_by
    report = asyncio.run(
        ingest_documents(
            docs_dir=args.docs_dir,
            bm25_params_path=args.bm25_path,
            recreate=args.recreate,
            namespace_by=namespace_by,
            max_chars=args.max_chars,
            overlap=args.overlap,
        )
    )
    print(format_ingestion_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
