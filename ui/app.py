"""Streamlit entrypoint for CB-Assist: chat interface + live Agent Activity Panel.

Why: connects to the FastAPI SSE backend via `CBAssistClient`, streams tokens and live
`ActivityEvent` updates into side-by-side chat and activity columns, persists session
state across turns, and renders HITL approval controls and friendly error banners.

Task: T12  (see docs/todo/T12-*.md)
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any

import streamlit as st

from ui.api_client import APIError, CBAssistClient
from ui.components.activity_panel import (
    ActivityTracker,
    render_activity_history,
    render_activity_tracker,
)
from ui.components.chat import render_approval_box, render_chat_history, render_citations
from ui.components.sidebar import render_sidebar


def _init_session_state() -> None:
    st.session_state.setdefault("auth_token", None)
    st.session_state.setdefault("auth_user", None)
    st.session_state.setdefault("thread_id", str(uuid.uuid4()))
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("activity_history", [])
    st.session_state.setdefault("pending_approval", None)
    st.session_state.setdefault("rate_limit_notice", None)


async def _stream_turn(
    client: CBAssistClient,
    token: str,
    prompt: str,
    thread_id: str,
    *,
    answer_slot: Any,
    activity_slot: Any,
    tracker: ActivityTracker,
) -> dict[str, Any]:
    tokens: list[str] = []
    citations: list[dict[str, Any]] = []
    final_answer = ""
    pending_approval: dict[str, Any] | None = None
    stream_error: str | None = None

    async for evt in client.stream_chat(token, prompt, thread_id=thread_id):
        if evt.event == "activity":
            tracker.apply(evt.data)
            render_activity_tracker(tracker, activity_slot)
        elif evt.event == "token":
            chunk = str(evt.data.get("text") or "")
            if chunk:
                tokens.append(chunk)
                answer_slot.markdown("".join(tokens))
        elif evt.event == "citations":
            citations = list(evt.data.get("citations") or [])
        elif evt.event == "approval_required":
            pending_approval = dict(evt.data)
            tracker.apply(
                {
                    "node": "human_approval",
                    "kind": "approval.required",
                    "status": "blocked",
                    "detail": pending_approval,
                }
            )
            render_activity_tracker(tracker, activity_slot)
        elif evt.event == "error":
            stream_error = str(evt.data.get("message") or "An error occurred during generation.")
        elif evt.event == "done":
            if evt.data.get("final_answer"):
                final_answer = str(evt.data["final_answer"])

    if not final_answer:
        final_answer = "".join(tokens)

    return {
        "final_answer": final_answer,
        "citations": citations,
        "pending_approval": pending_approval,
        "error": stream_error,
    }


def main() -> None:
    """Render the CB-Assist Streamlit web application."""
    st.set_page_config(page_title="CB-Assist", layout="wide")
    _init_session_state()

    api_base_url = os.environ.get("API_BASE_URL", "http://localhost:8000")
    client = CBAssistClient(base_url=api_base_url)

    render_sidebar(client)

    token = st.session_state.get("auth_token")
    if not token:
        st.info("Sign in from the sidebar to start chatting with CB-Assist.")
        return

    chat_col, activity_col = st.columns([2, 1], gap="large")

    with activity_col:
        st.subheader("Agent Activity Panel")
        live_activity_slot = st.empty()
        render_activity_history(st.session_state["activity_history"])

    with chat_col:
        st.subheader("Conversation")
        render_chat_history(client)
        render_approval_box(client)

        prompt = st.chat_input("Ask about Commercial Bank policies, incidents, or services...")
        if prompt:
            st.session_state["rate_limit_notice"] = None
            thread_id = str(st.session_state["thread_id"])
            st.session_state["messages"].append(
                {
                    "id": f"user-{len(st.session_state['messages'])}",
                    "role": "user",
                    "content": prompt,
                }
            )
            with st.chat_message("user"):
                st.markdown(prompt)

            tracker = ActivityTracker(turn_label=prompt)
            with st.chat_message("assistant"):
                answer_slot = st.empty()
                try:
                    with st.status("Running CB-Assist agents...", expanded=False) as status_box:
                        outcome = asyncio.run(
                            _stream_turn(
                                client,
                                str(token),
                                prompt,
                                thread_id,
                                answer_slot=answer_slot,
                                activity_slot=live_activity_slot,
                                tracker=tracker,
                            )
                        )
                        status_box.update(
                            label=tracker.state_label or "Completed",
                            state="error" if outcome["error"] else "complete",
                        )
                except APIError as exc:
                    if exc.status_code == 429:
                        st.session_state["rate_limit_notice"] = exc.user_message
                    elif exc.status_code == 401:
                        st.session_state["auth_token"] = None
                        st.session_state["auth_user"] = None
                    st.error(exc.user_message)
                    return
                except Exception:
                    st.error("Unable to reach the CB-Assist API. Please try again.")
                    return

                if outcome["error"]:
                    st.error(outcome["error"])
                if outcome["final_answer"]:
                    answer_slot.markdown(outcome["final_answer"])
                    render_citations(outcome["citations"])

            st.session_state["activity_history"].append(tracker)
            if outcome["pending_approval"]:
                st.session_state["pending_approval"] = outcome["pending_approval"]
            if outcome["final_answer"]:
                st.session_state["messages"].append(
                    {
                        "id": f"asst-{len(st.session_state['messages'])}",
                        "role": "assistant",
                        "content": outcome["final_answer"],
                        "citations": outcome["citations"],
                    }
                )
            st.rerun()


if __name__ == "__main__":
    main()
