"""LLM factory package exposing Gemini chat model helpers.

Task: T01  (see docs/todo/T01-*.md)
"""

from cb_assistant.llm.gemini import ModelKind, ainvoke_chat, get_chat_model

__all__ = ["ModelKind", "ainvoke_chat", "get_chat_model"]
