"""Configuration loader with built-in .env fallback."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # Fallback .env reader when python-dotenv is not installed
    for env_candidate in (Path(".env"), Path(__file__).resolve().parent.parent / ".env"):
        if env_candidate.is_file():
            for line in env_candidate.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            break

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()
VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./db/faiss_index")
CONVERSATION_DB_PATH = os.getenv("CONVERSATION_DB_PATH", "db/conversations.db")
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
