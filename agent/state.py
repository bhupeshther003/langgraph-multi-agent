"""state.py — Shared AgentState TypedDict for LangGraph"""

from typing import TypedDict, Annotated, List, Optional
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State shared across all agents in the graph."""
    task: str                                      # Original user task
    messages: Annotated[List, add_messages]        # Full message history
    research_data: Optional[str]                   # Output from Researcher
    draft: Optional[str]                           # Output from Writer
    critique: Optional[str]                        # Output from Critic
    final_output: Optional[str]                    # Final approved output
    next_agent: Optional[str]                      # Supervisor's routing decision
    iteration: int                                 # Loop counter (prevent infinite loops)
