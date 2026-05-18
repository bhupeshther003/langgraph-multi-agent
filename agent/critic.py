"""critic.py — Critic agent: reviews the draft and suggests improvements"""
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from agent.state import AgentState

llm = ChatOpenAI(model="gpt-4o", temperature=0)

def critic_node(state: AgentState) -> dict:
    messages = [
        SystemMessage(content="You are a critical editor. Review the draft and improve it. Return only the improved final version."),
        HumanMessage(content=f"Original task: {state['task']}\n\nDraft to review:\n{state.get('draft', '')}"),
    ]
    response = llm.invoke(messages)
    return {"critique": "reviewed", "draft": response.content}
