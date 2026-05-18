"""
graph.py — LangGraph StateGraph: Supervisor → Researcher / Writer / Critic → HITL → Output
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from agent.state import AgentState
from agent.supervisor import supervisor_node
from agent.researcher import researcher_node
from agent.writer import writer_node
from agent.critic import critic_node


def route_to_agent(state: AgentState) -> str:
    """Conditional edge: Supervisor decides the next agent or END."""
    next_agent = state.get("next_agent", END)
    if state.get("iteration", 0) > 5:
        return END  # Safety guard against infinite loops
    return next_agent


def build_graph(persist: bool = True):
    """
    Build and compile the multi-agent graph.

    Graph structure:
        supervisor ──(conditional)──► researcher → supervisor
                                  ──► writer     → supervisor
                                  ──► critic     → supervisor
                                  ──► END
    """
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("writer",     writer_node)
    builder.add_node("critic",     critic_node)

    # Entry point
    builder.set_entry_point("supervisor")

    # Conditional routing from supervisor
    builder.add_conditional_edges(
        "supervisor",
        route_to_agent,
        {
            "researcher": "researcher",
            "writer":     "writer",
            "critic":     "critic",
            END:          END,
        },
    )

    # After each sub-agent, return to supervisor
    builder.add_edge("researcher", "supervisor")
    builder.add_edge("writer",     "supervisor")
    builder.add_edge("critic",     "supervisor")

    # Optional: HITL — pause before critic runs
    if persist:
        memory = SqliteSaver.from_conn_string("checkpoints.db")
        return builder.compile(
            checkpointer=memory,
            interrupt_before=["critic"],  # Human approves before critic reviews
        )

    return builder.compile()
