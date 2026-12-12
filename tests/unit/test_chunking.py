"""Markdown heading-based chunking tests (section titles, overlap, metadata, corpus).

Task: T02  (see docs/todo/T02-*.md)
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from cb_assistant.domain import AccessLevel, Department, DocumentType
from cb_assistant.retrieval.chunking import (
    chunk_markdown,
    load_and_chunk_directory,
    parse_document,
    slugify_section,
)
from cb_assistant.retrieval.models import DocumentMeta, date_to_unix_ts

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "documents"


def _sample_meta(doc_id: str = "INC-2026-999") -> DocumentMeta:
    return DocumentMeta(
        doc_id=doc_id,
        title="Sample Incident",
        department=Department.PAYMENTS,
        document_type=DocumentType.INCIDENT,
        access_level=AccessLevel.CONFIDENTIAL,
        created_date=date(2026, 8, 15),
        severity="SEV1",
        tags=["payments", "kafka"],
    )


def test_chunk_by_heading_preserves_sections_and_skips_empty() -> None:
    body = """# INC-2026-999 - Sample Incident

## Summary
A brief summary of the event.

## Empty Section

## Root Cause
Consumers were not idempotent on rebalance.

## Resolution
Replayed events were deduplicated.
"""
    chunks = chunk_markdown(_sample_meta(), body)

    assert [c.section for c in chunks] == ["Summary", "Root Cause", "Resolution"]
    assert [c.id for c in chunks] == [
        "INC-2026-999#summary",
        "INC-2026-999#root-cause",
        "INC-2026-999#resolution",
    ]
    assert all(c.text.strip() for c in chunks)
    assert all(c.char_end > c.char_start for c in chunks)

    meta_dict = chunks[1].to_pinecone_metadata()
    assert meta_dict["doc_id"] == "INC-2026-999"
    assert meta_dict["section"] == "Root Cause"
    assert meta_dict["department"] == "payments"
    assert meta_dict["document_type"] == "incident"
    assert meta_dict["access_level"] == "confidential"
    assert meta_dict["created_date"] == "2026-08-15"
    assert meta_dict["created_ts"] == date_to_unix_ts(date(2026, 8, 15))
    assert meta_dict["tags"] == ["payments", "kafka"]


def test_long_section_splits_with_max_chars_and_overlap() -> None:
    sentence = "Payment reconciliation detected duplicate ledger postings after rebalance. "
    long_body = "## Root Cause\n" + (sentence * 35)
    chunks = chunk_markdown(_sample_meta(), long_body, max_chars=400, overlap=80)

    assert len(chunks) >= 3
    assert all(len(c.text) <= 400 for c in chunks)
    assert all(c.text.strip() for c in chunks)
    expected_ids = [f"INC-2026-999#root-cause#{i}" for i in range(1, len(chunks) + 1)]
    assert [c.id for c in chunks] == expected_ids
    # Adjacent chunks share overlapping text.
    assert chunks[0].text[-30:] in chunks[1].text


def test_preamble_without_headings_falls_back_to_overview() -> None:
    body = "# Title Only\n\nStandalone policy paragraph without subheadings."
    chunks = chunk_markdown(_sample_meta("POL-001"), body)

    assert len(chunks) == 1
    assert chunks[0].section == "Overview"
    assert chunks[0].id == "POL-001#overview"


def test_invalid_chunk_params_raise() -> None:
    with pytest.raises(ValueError):
        chunk_markdown(_sample_meta(), "## S\nhello", max_chars=0)
    with pytest.raises(ValueError):
        chunk_markdown(_sample_meta(), "## S\nhello", max_chars=100, overlap=100)


def test_slugify_section() -> None:
    assert slugify_section("Root Cause & Impact (SEV1)") == "root-cause-impact-sev1"
    assert slugify_section("   ") == "overview"


def test_full_corpus_30_docs_chunks_cleanly() -> None:
    docs, chunks = load_and_chunk_directory(DOCS_DIR)

    assert len(docs) == 30
    assert len(chunks) >= 30
    assert all(c.text.strip() for c in chunks)
    assert all(len(c.text) <= 1200 for c in chunks)
    # Vector IDs must be globally unique across the entire corpus.
    chunk_ids = [c.id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    # All 6 document_type namespaces are represented.
    namespaces = {c.document_type.value for c in chunks}
    assert namespaces == {
        "architecture",
        "incident",
        "meeting_notes",
        "policy",
        "product_spec",
        "runbook",
    }

    # Spot-check a single document parse.
    sample_meta, _ = parse_document(DOCS_DIR / "incidents" / "INC-2026-118.md")
    assert sample_meta.doc_id == "INC-2026-118"
    assert sample_meta.access_level is AccessLevel.CONFIDENTIAL
