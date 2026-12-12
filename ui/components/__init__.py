"""Streamlit UI components package (sidebar, chat, live agent activity panel).

Task: T12  (see docs/todo/T12-*.md)
"""

from ui.components.activity_panel import (
    ActivityTracker,
    render_activity_history,
    render_activity_tracker,
)
from ui.components.chat import render_approval_box, render_chat_history, render_citations
from ui.components.sidebar import load_demo_users, render_sidebar
from ui.components.theme import (
    build_neural_mesh_html,
    build_thinking_orb_html,
    inject_cyber_theme,
    render_bot_header,
    render_neural_mesh,
    render_thinking_orb,
)

__all__ = [
    "ActivityTracker",
    "build_neural_mesh_html",
    "build_thinking_orb_html",
    "inject_cyber_theme",
    "load_demo_users",
    "render_activity_history",
    "render_activity_tracker",
    "render_approval_box",
    "render_bot_header",
    "render_chat_history",
    "render_citations",
    "render_neural_mesh",
    "render_sidebar",
    "render_thinking_orb",
]
