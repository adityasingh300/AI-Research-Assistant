"""Backward-compatible alias pointing to SQLiteConversationMemory."""

from db.sqlite_memory import SQLiteConversationMemory, conversation_memory

__all__ = ["SQLiteConversationMemory", "conversation_memory"]
