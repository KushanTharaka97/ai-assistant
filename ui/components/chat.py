"""Main chat column component: message history, citations expander, feedback, and HITL approval.

Why: renders conversational turns cleanly with expandable document citations,
thumbs-up/down feedback submission (`POST /feedback`), and Admin Approve/Reject
controls (`POST /chat/approve`) whenever a high-risk tool triggers an interrupt.

Task: T12  (see docs/todo/T12-*.md)
"""

from __future__ import annotations

import asyncio
from typing import Any

import streamlit as st

from ui.api_client import APIError, CBAssistClient


def render_citations(citations: list[dict[str, Any]]) -> None:
    """Render document citations inside a collapsible expander."""
    if not citations:
        return
    with st.expander(f"Citations ({len(citations)})", expanded=False):
        for cit in citations:
            doc_id = cit.get("doc_id", "DOC")
            title = cit.get("title", doc_id)
            section = cit.get("section", "")
            score = cit.get("score")
            score_str = f" — score `{float(score):.2f}`" if score is not None else ""
            sec_str = f" ({section})" if section else ""
            st.markdown(f"- **`[{doc_id}]`** {title}{sec_str}{score_str}")


def render_chat_history(client: CBAssistClient) -> None:
    """Render all persisted messages in `st.session_state['messages']` with feedback buttons."""
    messages: list[dict[str, Any]] = st.session_state.get("messages") or []
    token = str(st.session_state.get("auth_token") or "")
    thread_id = str(st.session_state.get("thread_id") or "")

    for idx, msg in enumerate(messages):
        role = msg.get("role", "assistant")
        with st.chat_message(role):
            st.markdown(str(msg.get("content", "")))
            if role == "assistant":
                render_citations(list(msg.get("citations") or []))
                msg_id = str(msg.get("id") or f"msg-{idx}")
                _render_feedback_row(client, token, thread_id, msg_id)


def _render_feedback_row(
    client: CBAssistClient,
    token: str,
    thread_id: str,
    message_id: str,
) -> None:
    if not token:
        return
    col_up, col_down, _ = st.columns([1, 1, 8])
    with col_up:
        if st.button("👍", key=f"fb_up_{message_id}", help="Helpful response"):
            _send_feedback(client, token, thread_id, message_id, "up")
    with col_down:
        if st.button("👎", key=f"fb_down_{message_id}", help="Needs improvement"):
            _send_feedback(client, token, thread_id, message_id, "down")


def _send_feedback(
    client: CBAssistClient,
    token: str,
    thread_id: str,
    message_id: str,
    rating: str,
) -> None:
    try:
        asyncio.run(
            client.submit_feedback(
                token,
                thread_id=thread_id,
                message_id=message_id,
                rating=rating,
            )
        )
        st.toast("Feedback recorded. Thank you!")
    except APIError as exc:
        st.error(exc.user_message)
    except Exception:
        st.error("Failed to submit feedback.")


def render_approval_box(client: CBAssistClient) -> None:
    """Render Approve/Reject buttons when `pending_approval` is active in session state."""
    pending: dict[str, Any] | None = st.session_state.get("pending_approval")
    if not pending:
        return

    token = str(st.session_state.get("auth_token") or "")
    thread_id = str(pending.get("thread_id") or st.session_state.get("thread_id") or "")
    tool_name = str(pending.get("tool") or "high-risk tool")
    reason = str(pending.get("reason") or "Administrator approval is required.")
    args = pending.get("args") or {}

    st.warning(f"**Approval Required:** `{tool_name}`\n\n{reason}")
    if args:
        st.json(args)

    comment = st.text_input(
        "Approval comment (optional)",
        key=f"hitl_comment_{thread_id}_{tool_name}",
    )
    col_approve, col_reject = st.columns(2)
    with col_approve:
        if st.button("Approve", type="primary", use_container_width=True):
            _submit_approval(client, token, thread_id, approve=True, comment=comment)
    with col_reject:
        if st.button("Reject", use_container_width=True):
            _submit_approval(client, token, thread_id, approve=False, comment=comment)


def _submit_approval(
    client: CBAssistClient,
    token: str,
    thread_id: str,
    *,
    approve: bool,
    comment: str,
) -> None:
    try:
        result = asyncio.run(
            client.approve(token, thread_id=thread_id, approve=approve, comment=comment)
        )
    except APIError as exc:
        if exc.status_code == 429:
            st.session_state["rate_limit_notice"] = exc.user_message
        st.error(exc.user_message)
        return
    except Exception:
        st.error("Failed to submit approval decision.")
        return

    st.session_state["pending_approval"] = None
    messages: list[dict[str, Any]] = st.session_state.setdefault("messages", [])
    messages.append(
        {
            "id": f"hitl-{len(messages)}",
            "role": "assistant",
            "content": str(result.get("final_answer") or "Approval decision processed."),
            "citations": list(result.get("citations") or []),
        }
    )
    st.rerun()
