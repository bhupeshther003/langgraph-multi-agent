"""researcher.py — Researcher agent: searches and retrieves information"""
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from agent.state import AgentState

llm = ChatOpenAI(model="gpt-4o", temperature=0)
search = TavilySearchResults(max_results=5)

def researcher_node(state: AgentState) -> dict:
    query = state["task"]
    results = search.invoke(query)
    summary = "\n".join([r["content"] for r in results[:3]])
    return {"research_data": summary}
