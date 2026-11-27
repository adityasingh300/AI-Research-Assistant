"""Embeddings generator supporting OpenAI, Gemini, and deterministic offline hashing."""

from __future__ import annotations

import hashlib
import os
import re

import numpy as np
from utils.logger import api_logger

OFFLINE_EMBEDDING_DIM = 384


def _local_deterministic_embedding(text: str, dim: int = OFFLINE_EMBEDDING_DIM) -> list[float]:
    """Build a normalized 384-dim feature vector using unigrams and bigrams."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()

    features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


def get_embedding(text: str, model: str | None = None) -> list[float]:
    """Return embedding vector via OpenAI, Gemini, or deterministic offline projection."""
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        try:
            from openai import OpenAI

            chosen_model = model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
            client = OpenAI(api_key=openai_key)
            response = client.embeddings.create(input=text, model=chosen_model)
            return list(response.data[0].embedding)
        except Exception as exc:
            api_logger.warning(f"OpenAI embedding failed, falling back to offline vectors: {exc}")

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            from google import genai

            client = genai.Client(api_key=gemini_key)
            res = client.models.embed_content(model="text-embedding-004", contents=text)
            if res.embeddings:
                return list(res.embeddings[0].values)
        except Exception as exc:
            api_logger.warning(f"Gemini embedding failed, falling back to offline vectors: {exc}")

    return _local_deterministic_embedding(text)
