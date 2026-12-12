"""Sidebar component: demo-user login, role badge, session ID, New Session, rate-limit status.

Why: authenticates callers against `POST /auth/login` using accounts loaded from
`data/users.json` (never hardcoding credentials in source code), displays verified JWT
role/department badges, manages `thread_id` resets, and surfaces rate-limit notices.

Task: T12  (see docs/todo/T12-*.md)
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

from ui.api_client import APIError, CBAssistClient

_DEFAULT_USERS_FILE = Path(__file__).resolve().parents[2] / "data" / "users.json"

_ROLE_BADGE_COLORS: dict[str, str] = {
    "viewer": "blue",
    "analyst": "orange",
    "admin": "red",
}


def load_demo_users(users_path: Path = _DEFAULT_USERS_FILE) -> list[dict[str, str]]:
    """Load demo user records from `data/users.json` without hardcoding credentials."""
    if not users_path.exists():
        return []
    try:
        raw = json.loads(users_path.read_text(encoding="utf-8"))
        users = raw.get("users") if isinstance(raw, dict) else None
        if not isinstance(users, list):
            return []
        return [
            {
                "username": str(u.get("username", "")),
                "password": str(u.get("password", "")),
                "role": str(u.get("role", "")),
                "full_name": str(u.get("full_name", "")),
                "department": str(u.get("department", "")),
            }
            for u in users
            if isinstance(u, dict) and u.get("username")
        ]
    except Exception:
        return []


def render_sidebar(client: CBAssistClient) -> None:
    """Render login/session controls and rate-limit status in `st.sidebar`."""
    with st.sidebar:
        st.title("CB-Assist")
        st.caption("Commercial Bank Enterprise Assistant")
        st.divider()

        token = st.session_state.get("auth_token")
        user = st.session_state.get("auth_user")

        if not token or not user:
            st.subheader("Sign In")
            demo_users = load_demo_users()
            if demo_users:
                labels = [
                    f"{u['full_name'] or u['username']} ({u['role'].upper()})"
                    for u in demo_users
                ]
                selected_idx = st.selectbox(
                    "Demo account",
                    options=list(range(len(demo_users))),
                    format_func=lambda i: labels[i],
                )
                chosen = demo_users[selected_idx]
                if st.button("Sign in with selected demo user", use_container_width=True):
                    _perform_login(client, chosen["username"], chosen["password"])
                st.divider()

            with st.form("manual_login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in", use_container_width=True)
                if submitted:
                    _perform_login(client, username.strip(), password)
            return

        role = str(user.get("role", "viewer")).lower()
        color = _ROLE_BADGE_COLORS.get(role, "gray")
        st.markdown(f"**User:** `{user.get('user_id', '')}`")
        st.markdown(f"**Role:** :{color}[**{role.upper()}**]")
        st.markdown(f"**Department:** `{user.get('department', '')}`")

        st.divider()
        st.markdown(f"**Session ID:** `{st.session_state.get('thread_id', '')}`")
        if st.button("New session", use_container_width=True):
            st.session_state["thread_id"] = str(uuid.uuid4())
            st.session_state["messages"] = []
            st.session_state["activity_history"] = []
            st.session_state["pending_approval"] = None
            st.session_state["rate_limit_notice"] = None
            st.rerun()

        if st.button("Sign out", use_container_width=True):
            for key in (
                "auth_token",
                "auth_user",
                "messages",
                "activity_history",
                "pending_approval",
                "rate_limit_notice",
            ):
                st.session_state[key] = None if key.startswith("auth_") else []
            st.session_state["pending_approval"] = None
            st.session_state["rate_limit_notice"] = None
            st.rerun()

        st.divider()
        st.subheader("Rate Limit Status")
        notice = st.session_state.get("rate_limit_notice")
        if notice:
            st.warning(str(notice))
        else:
            st.success("Within per-role token bucket limit")


def _perform_login(client: CBAssistClient, username: str, password: str) -> None:
    if not username or not password:
        st.error("Please enter both username and password.")
        return
    try:
        data: dict[str, Any] = asyncio.run(client.login(username, password))
    except APIError as exc:
        st.error(exc.user_message)
        return
    except Exception:
        st.error("Could not reach the CB-Assist API. Verify the backend is running.")
        return

    st.session_state["auth_token"] = data["access_token"]
    st.session_state["auth_user"] = {
        "user_id": data["user_id"],
        "role": data["role"],
        "department": data["department"],
    }
    st.session_state["thread_id"] = str(uuid.uuid4())
    st.session_state["messages"] = []
    st.session_state["activity_history"] = []
    st.session_state["pending_approval"] = None
    st.session_state["rate_limit_notice"] = None
    st.rerun()
