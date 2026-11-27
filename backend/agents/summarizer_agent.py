"""Summarizer Agent: Synthesizes retrieved chunks into a grounded answer."""

from __future__ import annotations

from utils.llm_client import call_llm, generate_offline_summary
from utils.logger import agent_logger


class SummarizerAgent:
    def __init__(self) -> None:
        self.name = "Summarizer Agent"
        agent_logger.info(f"{self.name} initialized")

    def summarize(self, query: str, chunks: list[str], conversation_context: str = ""):
        agent_logger.info(f"{self.name}: Starting summarization for query='{query}'")
        if not chunks:
            return {
                "status": "error",
                "message": "No chunks to summarize",
                "summary": "",
            }

        context = "\n\n---\n\n".join(chunks)
        conversation_prefix = f"{conversation_context}\n\n" if conversation_context else ""

        prompt = (
            f"{conversation_prefix}You are a document-based Q&A assistant. Answer ONLY using information explicitly found in the provided context.\n\n"
            f"Context from documents:\n{context}\n\n"
            f"User's Question: {query}\n\n"
            "If the answer is not in the context, reply: 'This information is not found in the document.'"
        )

        try:
            summary, backend = call_llm(
                prompt=prompt,
                system_prompt=(
                    "You are a grounded research assistant. Answer strictly from the provided document context."
                ),
                temperature=0.2,
            )
            return {
                "status": "success",
                "summary": summary,
                "num_chunks_used": len(chunks),
                "backend": backend,
            }
        except Exception as exc:
            agent_logger.info(f"{self.name}: Using offline extractive synthesis ({exc})")
            summary = generate_offline_summary(query, chunks)
            return {
                "status": "success",
                "summary": summary,
                "num_chunks_used": len(chunks),
                "backend": "offline-extractive",
            }
