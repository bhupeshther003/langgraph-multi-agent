"""supervisor.py — Supervisor agent: reads state, decides next agent"""

import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from agent.state import AgentState

llm = ChatOpenAI(model="gpt-4o", temperature=0)

SYSTEM_PROMPT = """You are a supervisor managing a team of AI agents.
Given the current task and state, decide which agent to call next:
- "researcher" — if more information is needed
- "writer"     — if research is complete and a draft is needed
- "critic"     — if a draft exists and needs review
- "FINISH"     — if the task is complete

Respond with ONLY one word: researcher, writer, critic, or FINISH."""


def supervisor_node(state: AgentState) -> dict:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""
Task: {state['task']}
Research done: {'Yes' if state.get('research_data') else 'No'}
Draft exists: {'Yes' if state.get('draft') else 'No'}
Critique done: {'Yes' if state.get('critique') else 'No'}
Iteration: {state.get('iteration', 0)}
        """.strip()),
    ]
    response = llm.invoke(messages)
    decision = response.content.strip().lower()

    if decision == "finish":
        return {
            "next_agent": "__end__",
            "final_output": state.get("draft", "No output generated."),
            "iteration": state.get("iteration", 0) + 1,
        }

    return {
        "next_agent": decision,
        "iteration": state.get("iteration", 0) + 1,
    }
