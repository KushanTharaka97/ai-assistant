"""Live Agent Activity Panel state tracker and Streamlit renderer.

Why: turns raw `ActivityEvent` SSE payloads into structured, human-readable progress
sections (active node, tool calls with latency, retrieval hits/namespaces, memory
events, validation verdicts, RLM plan + batch progress, and final-response status)
for real-time transparency and per-turn history inspection.

Task: T12  (see docs/todo/T12-*.md)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActivityTracker:
    """Pure state reducer for one chat turn's `ActivityEvent` stream."""

    turn_label: str = "Current Turn"
    current_node: str = "idle"
    state_label: str = "Waiting"
    route: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    retrieval: dict[str, Any] = field(default_factory=dict)
    memory: list[dict[str, Any]] = field(default_factory=list)
    validation: dict[str, Any] = field(default_factory=dict)
    rlm_plan: str = ""
    rlm_batches: list[dict[str, Any]] = field(default_factory=list)
    rlm_summary: dict[str, Any] = field(default_factory=dict)
    final_status: str = ""
    raw_events: list[dict[str, Any]] = field(default_factory=list)

    def apply(self, event: dict[str, Any]) -> None:
        """Ingest one `ActivityEvent` dict (`{ts, node, kind, status, detail}`)."""
        self.raw_events.append(dict(event))
        node = str(event.get("node") or "")
        kind = str(event.get("kind") or "")
        status = str(event.get("status") or "ok")
        detail = event.get("detail") if isinstance(event.get("detail"), dict) else {}

        if node:
            self.current_node = node

        if kind == "node.enter":
            self.state_label = f"Running {node}..."
        elif kind == "node.exit":
            if node == "supervisor" and detail.get("route"):
                self.route = str(detail["route"])
            if status in ("error", "blocked"):
                self.state_label = f"{node} ({status})"
        elif kind == "retrieval.started":
            self.retrieval = {
                "status": "running",
                "namespaces": detail.get("namespaces", []),
                "alpha": detail.get("alpha"),
            }
        elif kind == "retrieval.completed":
            self.retrieval = {
                **self.retrieval,
                "status": status,
                "hits": detail.get("hits", 0),
                "doc_ids": detail.get("doc_ids", []),
            }
        elif kind == "tool.start":
            self.tools.append(
                {
                    "tool": str(detail.get("tool") or "unknown"),
                    "status": "running",
                    "latency_ms": None,
                }
            )
        elif kind == "tool.end":
            tool_name = str(detail.get("tool") or "unknown")
            updated = False
            for entry in reversed(self.tools):
                if entry["tool"] == tool_name and entry["status"] == "running":
                    entry["status"] = status
                    entry["latency_ms"] = detail.get("latency_ms")
                    if detail.get("error_code"):
                        entry["error_code"] = detail["error_code"]
                    updated = True
                    break
            if not updated:
                self.tools.append(
                    {
                        "tool": tool_name,
                        "status": status,
                        "latency_ms": detail.get("latency_ms"),
                    }
                )
        elif kind in ("memory.loaded", "memory.updated"):
            self.memory.append({"kind": kind, "status": status, **detail})
        elif kind == "validation.completed":
            self.validation = {
                "passed": bool(detail.get("passed", status == "ok")),
                "status": status,
                "retries": detail.get("retries", 0),
                "reasons": detail.get("reasons", []),
            }
        elif kind == "rlm.plan_generated":
            self.rlm_plan = str(detail.get("plan") or "")
        elif kind == "rlm.batch_started":
            self.rlm_batches.append(
                {
                    "call": detail.get("call"),
                    "depth": detail.get("depth", 1),
                    "doc_ids": detail.get("doc_ids", []),
                    "status": "running",
                }
            )
        elif kind == "rlm.batch_finished":
            call_no = detail.get("call")
            matched = False
            for entry in reversed(self.rlm_batches):
                if entry.get("call") == call_no:
                    entry["status"] = status
                    entry["findings_count"] = detail.get("findings_count", 0)
                    matched = True
                    break
            if not matched:
                self.rlm_batches.append(
                    {
                        "call": call_no,
                        "depth": detail.get("depth", 1),
                        "doc_ids": detail.get("doc_ids", []),
                        "status": status,
                    }
                )
        elif kind == "rlm.aggregating":
            self.rlm_summary = {"status": status, **detail}
        elif kind == "approval.required":
            self.state_label = "Awaiting Admin Approval"
        elif kind == "response.generated":
            self.final_status = status
            self.state_label = "Completed" if status == "ok" else f"Finished ({status})"
        elif kind == "guard.blocked":
            self.final_status = "blocked"
            self.state_label = "Blocked by Input Guard"


def render_activity_tracker(tracker: ActivityTracker, container: Any) -> None:
    """Render an `ActivityTracker` into a Streamlit placeholder/container."""
    with container.container():
        st_mod = _get_streamlit()
        st_mod.markdown(f"**State:** `{tracker.state_label}` | **Node:** `{tracker.current_node}`")
        if tracker.route:
            st_mod.caption(f"Supervisor route: `{tracker.route}`")

        if tracker.memory:
            with st_mod.expander("Memory", expanded=False):
                for mem in tracker.memory:
                    st_mod.write(f"- `{mem['kind']}` ({mem['status']}): {mem}")

        if tracker.retrieval:
            hits = tracker.retrieval.get("hits", 0)
            namespaces = ", ".join(tracker.retrieval.get("namespaces") or []) or "all"
            st_mod.markdown(
                f"**Retrieval:** `{tracker.retrieval.get('status', 'ok')}` "
                f"— {hits} hit(s) in `{namespaces}`"
            )
            doc_ids = tracker.retrieval.get("doc_ids") or []
            if doc_ids:
                st_mod.caption("Docs: " + ", ".join(doc_ids))

        if tracker.tools:
            st_mod.markdown("**Tool Calls:**")
            for tool in tracker.tools:
                ms = f" ({tool['latency_ms']} ms)" if tool.get("latency_ms") is not None else ""
                st_mod.write(f"- `{tool['tool']}` — `{tool['status']}`{ms}")

        if tracker.rlm_plan or tracker.rlm_batches:
            with st_mod.expander("RLM Research", expanded=True):
                if tracker.rlm_plan:
                    st_mod.code(tracker.rlm_plan, language="python")
                for batch in tracker.rlm_batches:
                    st_mod.write(
                        f"- Batch #{batch.get('call')} (depth {batch.get('depth')}): "
                        f"`{batch.get('status')}` ({len(batch.get('doc_ids', []))} docs)"
                    )
                if tracker.rlm_summary:
                    st_mod.caption(f"Aggregation: {tracker.rlm_summary}")

        if tracker.validation:
            verdict = "PASS" if tracker.validation.get("passed") else "FAIL"
            st_mod.markdown(
                f"**Validation:** `{verdict}` (retries: {tracker.validation.get('retries', 0)})"
            )
            for reason in tracker.validation.get("reasons") or []:
                st_mod.caption(f"- {reason}")

        if tracker.final_status:
            st_mod.markdown(f"**Final Response:** `{tracker.final_status}`")


def render_activity_history(history: list[ActivityTracker]) -> None:
    """Render per-turn collapsible expanders for prior turns' activity."""
    st_mod = _get_streamlit()
    if not history:
        st_mod.caption("No activity yet. Send a message to inspect live agent execution.")
        return

    for idx, tracker in enumerate(reversed(history), start=1):
        turn_num = len(history) - idx + 1
        label = f"Turn {turn_num}: {tracker.turn_label[:40]} ({tracker.state_label})"
        with st_mod.expander(label, expanded=(idx == 1)):
            slot = st_mod.empty()
            render_activity_tracker(tracker, slot)


def _get_streamlit() -> Any:
    import streamlit as st

    return st
