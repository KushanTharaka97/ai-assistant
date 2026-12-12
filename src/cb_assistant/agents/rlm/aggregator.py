"""Aggregate batch findings into grouped recurring root causes with provenance.

Why: merges typed `BatchFinding` records across parallel RLM sub-agent batches,
counts recurring `root_cause_category` values, preserves document provenance, and
marks `incomplete=True` when any batch fails so downstream synthesis stays honest.

Task: T09  (see docs/todo/T09-*.md)
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

_NON_SNAKE_RE = re.compile(r"[^a-z0-9]+")


def normalize_category(raw: str) -> str:
    """Normalize a root-cause category label to canonical lowercase `snake_case`."""
    cleaned = _NON_SNAKE_RE.sub("_", raw.strip().lower()).strip("_")
    return cleaned or "unknown"


class BatchFinding(BaseModel):
    """Structured per-document finding emitted by an RLM batch analyzer."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    root_cause_category: str = Field(min_length=1)
    impact: str = ""
    resolution: str = ""
    evidence_quote: str = ""

    @field_validator("root_cause_category", mode="before")
    @classmethod
    def _normalize_root_cause(cls, value: object) -> str:
        return normalize_category(str(value or ""))


class RootCauseGroup(BaseModel):
    """Aggregated group of findings sharing the same `root_cause_category`."""

    model_config = ConfigDict(frozen=True)

    category: str = Field(min_length=1)
    count: int = Field(ge=1)
    doc_ids: list[str] = Field(default_factory=list)
    impacts: list[str] = Field(default_factory=list)
    resolutions: list[str] = Field(default_factory=list)


class ResearchFindings(BaseModel):
    """Final aggregated RLM output stored as a JSON-safe dict in `AgentState.findings`."""

    model_config = ConfigDict(frozen=True)

    group_by: str = "root_cause_category"
    total_documents: int = 0
    groups: list[RootCauseGroup] = Field(default_factory=list)
    root_cause_counts: dict[str, int] = Field(default_factory=dict)
    findings: list[BatchFinding] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    incomplete: bool = False
    failed_batches: int = 0
    failure_reasons: list[str] = Field(default_factory=list)
    summary: str = ""


def aggregate_findings(
    batch_findings: Sequence[BatchFinding],
    *,
    group_by: str = "root_cause_category",
    incomplete: bool = False,
    failed_batches: int = 0,
    failure_reasons: Sequence[str] = (),
) -> ResearchFindings:
    """Deduplicate findings by `doc_id`, group by `group_by`, and rank recurring causes."""
    deduped: list[BatchFinding] = []
    seen_docs: set[str] = set()
    for finding in batch_findings:
        if finding.doc_id in seen_docs:
            continue
        seen_docs.add(finding.doc_id)
        deduped.append(finding)

    grouped: dict[str, list[BatchFinding]] = defaultdict(list)
    for finding in deduped:
        key_val = getattr(finding, group_by, None)
        category = normalize_category(str(key_val or finding.root_cause_category))
        grouped[category].append(finding)

    groups: list[RootCauseGroup] = []
    for category, items in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        groups.append(
            RootCauseGroup(
                category=category,
                count=len(items),
                doc_ids=[item.doc_id for item in items],
                impacts=[item.impact for item in items if item.impact],
                resolutions=[item.resolution for item in items if item.resolution],
            )
        )

    counts = {grp.category: grp.count for grp in groups}
    doc_ids = [item.doc_id for item in deduped]
    recurring = [
        f"{grp.category} ({grp.count}: {', '.join(grp.doc_ids)})"
        for grp in groups
        if grp.count >= 2
    ]
    singletons = [f"{grp.category} ({grp.doc_ids[0]})" for grp in groups if grp.count == 1]

    summary_parts = [f"Analyzed {len(deduped)} document(s)."]
    if recurring:
        summary_parts.append(f"Recurring causes: {'; '.join(recurring)}.")
    if singletons:
        summary_parts.append(f"Other causes: {'; '.join(singletons)}.")
    if incomplete:
        summary_parts.append(
            f"Note: {failed_batches} batch(es) failed or exceeded budget; findings are incomplete."
        )

    return ResearchFindings(
        group_by=group_by,
        total_documents=len(deduped),
        groups=groups,
        root_cause_counts=counts,
        findings=deduped,
        doc_ids=doc_ids,
        incomplete=incomplete or failed_batches > 0,
        failed_batches=failed_batches,
        failure_reasons=[str(r) for r in failure_reasons if str(r).strip()],
        summary=" ".join(summary_parts),
    )
