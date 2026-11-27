"""Critic Agent: Evaluates groundedness and identifies missing context gaps."""

from __future__ import annotations

import re

from utils.llm_client import call_llm
from utils.logger import agent_logger


class CriticAgent:
    def __init__(self) -> None:
        self.name = "Critic Agent"
        agent_logger.info(f"{self.name} initialized")

    def _offline_critique(self, query: str, summary: str, chunks: list[str]) -> dict:
        query_terms = set(re.findall(r"[a-z0-9]{4,}", query.lower()))
        summary_terms = set(re.findall(r"[a-z0-9]{4,}", summary.lower()))
        context_terms = set(re.findall(r"[a-z0-9]{4,}", " ".join(chunks[:3]).lower()))

        missing_from_summary = [t for t in query_terms if t in context_terms and t not in summary_terms]
        if missing_from_summary:
            gaps_text = f"Missing context terms related to: {', '.join(sorted(missing_from_summary)[:4])}"
            return {
                "status": "success",
                "critique": f"STRENGTHS: Grounded in retrieved chunks.\nGAPS: {gaps_text}\nSUGGESTIONS: Include details about {', '.join(sorted(missing_from_summary)[:4])}.",
                "suggestions": [f"Incorporate context details on '{t}'" for t in sorted(missing_from_summary)[:4]],
                "has_gaps": True,
            }

        return {
            "status": "success",
            "critique": "STRENGTHS: Accurate and grounded in document chunks.\nGAPS: None.\nSUGGESTIONS: None.",
            "suggestions": [],
            "has_gaps": False,
        }

    def critique(self, query: str, summary: str, chunks: list[str]):
        agent_logger.info(f"{self.name}: Starting critique for query='{query}'")
        if not summary:
            return {
                "status": "error",
                "message": "No summary to critique",
                "critique": "",
                "suggestions": [],
                "has_gaps": False,
            }

        context = "\n\n---\n\n".join(chunks[:3])
        prompt = (
            "Evaluate if the answer is factually accurate and based ONLY on the provided context.\n\n"
            f"Original Question: {query}\n\n"
            f"Provided Answer:\n{summary}\n\n"
            f"Available Context:\n{context}\n\n"
            "Respond with:\nSTRENGTHS: ...\nGAPS: ...\nSUGGESTIONS: ..."
        )

        try:
            critique, _ = call_llm(
                prompt=prompt,
                system_prompt="You are a critical evaluator ensuring comprehensive, grounded answers.",
                temperature=0.3,
            )
            suggestions: list[str] = []
            if "SUGGESTIONS:" in critique:
                sugg_text = critique.split("SUGGESTIONS:")[-1].strip()
                suggestions = [
                    s.strip()
                    for s in sugg_text.splitlines()
                    if s.strip() and not s.startswith("STRENGTHS") and not s.startswith("GAPS")
                ]

            gaps_part = critique.split("GAPS:")[-1].split("SUGGESTIONS:")[0].strip() if "GAPS:" in critique else ""
            has_gaps = bool(gaps_part) and "none" not in gaps_part.lower()
            return {
                "status": "success",
                "critique": critique,
                "suggestions": suggestions[:5],
                "has_gaps": has_gaps,
            }
        except Exception as exc:
            agent_logger.info(f"{self.name}: Using offline critique check ({exc})")
            return self._offline_critique(query, summary, chunks)
