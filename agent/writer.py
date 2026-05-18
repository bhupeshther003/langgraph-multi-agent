"""writer.py — Writer agent: turns research into a polished draft"""
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from agent.state import AgentState

llm = ChatOpenAI(model="gpt-4o", temperature=0.3)

def writer_node(state: AgentState) -> dict:
    messages = [
        SystemMessage(content="You are a skilled writer. Write a clear, concise output based on the research provided."),
        HumanMessage(content=f"Task: {state['task']}\n\nResearch:\n{state.get('research_data', 'No research available.')}"),
    ]
    response = llm.invoke(messages)
    return {"draft": response.content}
