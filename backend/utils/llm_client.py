"""Unified LLM helper supporting OpenAI, Google Gemini, and Offline Local Synthesis."""

from __future__ import annotations

import os
import re
from typing import Sequence

from utils.logger import api_logger


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def generate_offline_summary(query: str, chunks: Sequence[str]) -> str:
    """Synthesize a grounded extractive answer from retrieved chunks without an API key."""
    if not chunks:
        return "This information is not found in the document."

    query_terms = _tokenize(query)
    scored_sentences: list[tuple[float, str]] = []
    seen: set[str] = set()

    for chunk_idx, chunk in enumerate(chunks):
        sentences = re.split(r"(?<=[.!?])\s+|\n+", chunk.strip())
        for sent in sentences:
            cleaned = sent.strip()
            if len(cleaned) < 12:
                continue
            low = cleaned.lower()
            if low in seen:
                continue
            seen.add(low)
            overlap = len(query_terms & _tokenize(cleaned))
            score = (overlap / max(1, len(query_terms))) * 2.0 + max(0.0, 1.0 - chunk_idx * 0.15)
            scored_sentences.append((score, cleaned))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    top_sentences = [s for _, s in scored_sentences[:4]]
    if not top_sentences:
        return chunks[0][:400].strip()

    if len(top_sentences) == 1:
        return top_sentences[0]
    return "Based on the indexed documents:\n" + "\n".join(f"- {s}" for s in top_sentences)


def call_llm(
    prompt: str,
    system_prompt: str = "You are a helpful research assistant.",
    temperature: float = 0.2,
    model: str | None = None,
) -> tuple[str, str]:
    """Call OpenAI or Gemini if configured; raise RuntimeError if neither is available."""
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if openai_key:
        from openai import OpenAI

        chosen_model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        client = OpenAI(api_key=openai_key)
        response = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
        content = response.choices[0].message.content or ""
        api_logger.info(f"LLM response via OpenAI ({chosen_model})")
        return content.strip(), f"openai:{chosen_model}"

    if gemini_key:
        from google import genai
        from google.genai import types

        chosen_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        client = genai.Client(api_key=gemini_key)
        response = client.models.generate_content(
            model=chosen_model,
            contents=f"{system_prompt}\n\n{prompt}",
            config=types.GenerateContentConfig(temperature=temperature),
        )
        text = getattr(response, "text", "") or ""
        api_logger.info(f"LLM response via Gemini ({chosen_model})")
        return text.strip(), f"gemini:{chosen_model}"

    raise RuntimeError("No cloud LLM API key configured (OPENAI_API_KEY / GEMINI_API_KEY).")
