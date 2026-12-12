"""FastAPI application package for CB-Assist.

Task: T11  (see docs/todo/T11-*.md)
"""

from cb_assistant.api.main import AppContainer, app, create_app

__all__ = ["AppContainer", "app", "create_app"]
