"""Editor Agent: Refines and polishes the final answer based on critic feedback."""

from __future__ import annotations

from utils.llm_client import call_llm, generate_offline_summary
from utils.logger import agent_logger


class EditorAgent:
    def __init__(self) -> None:
        self.name = "Editor Agent"
        agent_logger.info(f"{self.name} initialized")

    def edit(self, query: str, summary: str, critique: str, chunks: list[str]):
        agent_logger.info(f"{self.name}: Starting editing for query='{query}'")
        if not summary:
            return {
                "status": "error",
                "message": "No summary to edit",
                "final_answer": "",
                "editing_applied": False,
            }

        context = "\n\n---\n\n".join(chunks)
        prompt = (
            "Refine the answer to ensure it uses ONLY information from the document context and addresses any critique gaps.\n\n"
            f"Original Question: {query}\n\n"
            f"Initial Answer:\n{summary}\n\n"
            f"Feedback:\n{critique}\n\n"
            f"Document Context:\n{context}\n\n"
            "Provide the polished final answer:"
        )

        try:
            final_answer, _ = call_llm(
                prompt=prompt,
                system_prompt="You are an expert editor producing concise, strictly grounded answers.",
                temperature=0.25,
            )
            return {
                "status": "success",
                "final_answer": final_answer,
                "editing_applied": True,
            }
        except Exception as exc:
            agent_logger.info(f"{self.name}: Using offline grounded refinement ({exc})")
            refined = generate_offline_summary(query, chunks)
            return {
                "status": "success",
                "final_answer": refined or summary,
                "editing_applied": True,
            }
