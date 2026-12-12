"""FastAPI route modules for auth, chat, search, feedback, admin, and health.

Task: T11  (see docs/todo/T11-*.md)
"""

from cb_assistant.api.routes import admin, auth, chat, feedback, health, search

__all__ = ["admin", "auth", "chat", "feedback", "health", "search"]
