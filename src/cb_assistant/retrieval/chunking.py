"""Markdown-aware chunking by heading; keeps doc_id, section title and char offsets.

Why: splitting on markdown headings (`##`, `###`) preserves semantic section boundaries
so citations point to meaningful sections (e.g. `Root Cause`) and RLM research agents
can fetch targeted sections, while bounding chunk length (<=1200 chars with overlap)
for embedding quality.

Task: T02  (see docs/todo/T02-*.md)
"""

from __future__ import annotations

import re
from pathlib import Path

import frontmatter

from cb_assistant.retrieval.models import Chunk, DocumentMeta

_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$", re.MULTILINE)
_H1_RE = re.compile(r"^#\s+.*$", re.MULTILINE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def slugify_section(section: str) -> str:
    """Convert a section title into a deterministic URL/vector-ID slug."""
    slug = _NON_ALNUM_RE.sub("-", section.strip().lower()).strip("-")
    return slug or "overview"


def parse_document(path: Path) -> tuple[DocumentMeta, str]:
    """Parse a markdown file's YAML front matter into `DocumentMeta` and body text."""
    post = frontmatter.load(str(path))
    meta = DocumentMeta.model_validate(dict(post.metadata))
    return meta, post.content


def _split_with_overlap(
    text: str,
    base_offset: int,
    *,
    max_chars: int,
    overlap: int,
) -> list[tuple[str, int, int]]:
    """Split a long section into overlapping windows of at most `max_chars`."""
    stripped = text.strip()
    if not stripped:
        return []
    leading_ws = len(text) - len(text.lstrip())
    start_base = base_offset + leading_ws

    if len(stripped) <= max_chars:
        return [(stripped, start_base, start_base + len(stripped))]

    windows: list[tuple[str, int, int]] = []
    pos = 0
    total = len(stripped)

    while pos < total:
        end = min(pos + max_chars, total)
        if end < total:
            # Prefer breaking on paragraph, newline, or sentence/word boundary.
            candidate = stripped[pos:end]
            split_at = max(
                candidate.rfind("\n\n"),
                candidate.rfind("\n"),
                candidate.rfind(". "),
                candidate.rfind(" "),
            )
            if split_at > max_chars // 3:
                end = pos + split_at + (1 if stripped[pos + split_at] == "." else 0)

        piece = stripped[pos:end].strip()
        if piece:
            piece_offset = stripped.find(piece, pos, end)
            actual_start = start_base + (piece_offset if piece_offset >= 0 else pos)
            windows.append((piece, actual_start, actual_start + len(piece)))

        if end >= total:
            break
        next_pos = max(pos + 1, end - overlap)
        pos = next_pos

    return windows


def _extract_sections(body: str) -> list[tuple[str, str, int]]:
    """Extract `(section_title, section_body, body_char_start)` tuples from markdown."""
    matches = list(_HEADING_RE.finditer(body))
    sections: list[tuple[str, str, int]] = []

    if not matches:
        cleaned = _H1_RE.sub("", body).strip()
        if cleaned:
            offset = body.find(cleaned)
            sections.append(("Overview", cleaned, max(0, offset)))
        return sections

    # Check for any non-H1 preamble content before the first ## heading.
    preamble_raw = body[: matches[0].start()]
    preamble_clean = _H1_RE.sub("", preamble_raw).strip()
    if preamble_clean:
        offset = body.find(preamble_clean)
        sections.append(("Overview", preamble_clean, max(0, offset)))

    for idx, match in enumerate(matches):
        title = match.group(2).strip()
        content_start = match.end()
        content_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        section_text = body[content_start:content_end]
        if section_text.strip():
            sections.append((title, section_text, content_start))

    return sections


def chunk_markdown(
    meta: DocumentMeta,
    body: str,
    *,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[Chunk]:
    """Split a markdown document into heading-aware chunks bounded by `max_chars`."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars.")

    raw_sections = _extract_sections(body)
    slug_totals: dict[str, int] = {}
    expanded: list[tuple[str, str, str, int, int]] = []

    for section_title, section_text, base_offset in raw_sections:
        slug = slugify_section(section_title)
        windows = _split_with_overlap(
            section_text,
            base_offset,
            max_chars=max_chars,
            overlap=overlap,
        )
        for text, char_start, char_end in windows:
            expanded.append((section_title, slug, text, char_start, char_end))
            slug_totals[slug] = slug_totals.get(slug, 0) + 1

    slug_seen: dict[str, int] = {}
    chunks: list[Chunk] = []
    for section_title, slug, text, char_start, char_end in expanded:
        slug_seen[slug] = slug_seen.get(slug, 0) + 1
        if slug_totals[slug] == 1:
            chunk_id = f"{meta.doc_id}#{slug}"
        else:
            chunk_id = f"{meta.doc_id}#{slug}#{slug_seen[slug]}"

        chunks.append(
            Chunk(
                id=chunk_id,
                doc_id=meta.doc_id,
                title=meta.title,
                section=section_title,
                department=meta.department,
                document_type=meta.document_type,
                access_level=meta.access_level,
                created_date=meta.created_date,
                created_ts=meta.created_ts,
                severity=meta.severity,
                tags=list(meta.tags),
                text=text,
                char_start=char_start,
                char_end=char_end,
            )
        )

    return chunks


def load_and_chunk_directory(
    docs_dir: Path,
    *,
    max_chars: int = 1200,
    overlap: int = 150,
) -> tuple[list[DocumentMeta], list[Chunk]]:
    """Load and chunk every markdown document under `docs_dir` in deterministic order."""
    documents: list[DocumentMeta] = []
    chunks: list[Chunk] = []

    for path in sorted(docs_dir.rglob("*.md")):
        meta, body = parse_document(path)
        documents.append(meta)
        chunks.extend(chunk_markdown(meta, body, max_chars=max_chars, overlap=overlap))

    return documents, chunks
