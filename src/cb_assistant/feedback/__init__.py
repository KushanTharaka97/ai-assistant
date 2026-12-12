"""Feedback persistence and weekly low-rated reporting package.

Task: T15  (see docs/todo/T15-*.md)
"""

from cb_assistant.feedback.store import (
    DEFAULT_FEEDBACK_DB,
    FeedbackRecord,
    FeedbackStore,
    generate_weekly_low_rated_report,
)

__all__ = [
    "DEFAULT_FEEDBACK_DB",
    "FeedbackRecord",
    "FeedbackStore",
    "generate_weekly_low_rated_report",
]
