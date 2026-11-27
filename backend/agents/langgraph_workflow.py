"""LangGraph Workflow Definition with lightweight fallback graph runner."""

from __future__ import annotations

from typing import Any, Callable, Dict

from agents.agent_state import AgentState
from agents.langgraph_nodes import (
    critic_node,
    editor_node,
    research_node,
    should_edit,
    skip_editor_node,
    summarizer_node,
)

try:
    from langgraph.graph import END, StateGraph  # type: ignore

    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
    END = "__end__"

    class _CompiledLocalGraph:
        def __init__(
            self,
            entry: str,
            nodes: Dict[str, Callable[[AgentState], AgentState]],
            edges: Dict[str, str],
            cond_edges: Dict[str, tuple[Callable[[AgentState], str], Dict[str, str]]],
        ) -> None:
            self.entry = entry
            self.nodes = nodes
            self.edges = edges
            self.cond_edges = cond_edges

        def invoke(self, initial_state: AgentState) -> AgentState:
            state = dict(initial_state)
            current = self.entry
            steps = 0
            while current != END and steps < 20:
                steps += 1
                fn = self.nodes[current]
                state = fn(state)  # type: ignore[arg-type]
                if state.get("status") == "error":
                    break
                if current in self.cond_edges:
                    router, mapping = self.cond_edges[current]
                    branch = router(state)  # type: ignore[arg-type]
                    current = mapping.get(branch, END)
                elif current in self.edges:
                    current = self.edges[current]
                else:
                    current = END
            return state  # type: ignore[return-value]

    class StateGraph:  # type: ignore[no-redef]
        def __init__(self, _state_schema: Any) -> None:
            self._nodes: Dict[str, Callable[[AgentState], AgentState]] = {}
            self._edges: Dict[str, str] = {}
            self._cond_edges: Dict[str, tuple[Callable[[AgentState], str], Dict[str, str]]] = {}
            self._entry = ""

        def add_node(self, name: str, fn: Callable[[AgentState], AgentState]) -> None:
            self._nodes[name] = fn

        def set_entry_point(self, name: str) -> None:
            self._entry = name

        def add_edge(self, src: str, dst: str) -> None:
            self._edges[src] = dst

        def add_conditional_edges(
            self,
            src: str,
            condition_fn: Callable[[AgentState], str],
            mapping: Dict[str, str],
        ) -> None:
            self._cond_edges[src] = (condition_fn, mapping)

        def compile(self) -> _CompiledLocalGraph:
            return _CompiledLocalGraph(self._entry, self._nodes, self._edges, self._cond_edges)


def create_agent_workflow():
    """Create and compile the multi-agent workflow graph."""
    workflow = StateGraph(AgentState)
    workflow.add_node("research", research_node)
    workflow.add_node("summarize", summarizer_node)
    workflow.add_node("critique", critic_node)
    workflow.add_node("edit", editor_node)
    workflow.add_node("skip_edit", skip_editor_node)

    workflow.set_entry_point("research")
    workflow.add_edge("research", "summarize")
    workflow.add_edge("summarize", "critique")
    workflow.add_conditional_edges(
        "critique",
        should_edit,
        {
            "edit": "edit",
            "skip_edit": "skip_edit",
        },
    )
    workflow.add_edge("edit", END)
    workflow.add_edge("skip_edit", END)

    return workflow.compile()


def get_workflow_visualization() -> str:
    """Return Mermaid diagram representing the Research -> Summarize -> Critique -> Edit flow."""
    if HAS_LANGGRAPH:
        try:
            graph = create_agent_workflow()
            return graph.get_graph().draw_mermaid()
        except Exception:
            pass
    return (
        "graph TD\n"
        "    START([Start]) --> research[Research Agent]\n"
        "    research --> summarize[Summarizer Agent]\n"
        "    summarize --> critique[Critic Agent]\n"
        "    critique -->|Has Gaps| edit[Editor Agent]\n"
        "    critique -->|No Gaps| skip[Skip Editor]\n"
        "    edit --> END([End])\n"
        "    skip --> END"
    )


agent_workflow = create_agent_workflow()
