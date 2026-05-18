# 🤖 LangGraph Multi-Agent Supervisor System

> A production-grade multi-agent orchestration system using LangGraph StateGraph — a Supervisor agent dynamically delegates tasks to specialized sub-agents (Researcher, Writer, Critic) with HITL checkpoints, conditional routing, and stateful conversation persistence.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-0.2-orange) ![LangChain](https://img.shields.io/badge/LangChain-0.2-green) ![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991)

---

## 📌 Overview

This project demonstrates **agentic AI orchestration** — the #1 skill gap in India's 2026 GenAI job market. Rather than a single LLM call, this system uses a graph of specialized agents that collaborate on complex, multi-step tasks.

**What makes this different:**
- 🧠 **Supervisor pattern** — one agent decides which specialist handles each step
- 🔁 **Conditional routing** — graph edges change based on task state
- 👤 **Human-in-the-loop (HITL)** — pauses for human review before publishing output
- 💾 **Stateful persistence** — conversations survive across sessions via SQLite checkpointer

---

## 🏗️ Agent Architecture

```
                    ┌─────────────────┐
         Input ──►  │   SUPERVISOR    │  ◄── decides next agent
                    │   (GPT-4o)      │
                    └────────┬────────┘
                             │  conditional routing
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
    ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
    │  RESEARCHER  │ │    WRITER    │ │    CRITIC    │
    │  web search  │ │ drafts text  │ │ reviews text │
    │  + retrieval │ │  + formats   │ │  + improves  │
    └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
           │                │                │
           └────────────────▼────────────────┘
                    ┌──────────────┐
                    │ HITL Review  │ ◄── human approves/rejects
                    └──────┬───────┘
                           ▼
                        Output
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Orchestration | LangGraph 0.2 (StateGraph) |
| LLM | OpenAI GPT-4o |
| LLM Framework | LangChain 0.2 |
| State Persistence | LangGraph SQLite Checkpointer |
| Web Search Tool | Tavily Search API |
| UI (optional) | Streamlit |
| Logging | Langfuse (optional) |

---

## 🚀 Quick Start

```bash
git clone https://github.com/bhupeshther003/langgraph-multi-agent.git
cd langgraph-multi-agent
pip install -r requirements.txt
cp .env.example .env   # Add OPENAI_API_KEY + TAVILY_API_KEY
python main.py
```

---

## 💻 Usage Example

```python
from agent.graph import build_graph

graph = build_graph()

result = graph.invoke({
    "task": "Research the latest developments in RAG systems and write a 200-word summary",
    "messages": [],
})

print(result["final_output"])
```

**Output:**
```
[Supervisor] → Delegating to Researcher
[Researcher] → Found 5 relevant sources
[Supervisor] → Delegating to Writer
[Writer]     → Draft ready (187 words)
[Supervisor] → Delegating to Critic
[Critic]     → 2 improvements suggested
[HITL]       → Awaiting human approval... ✅ Approved
[Final Output] → "Recent RAG developments include..."
```

---

## 📁 Project Structure

```
langgraph-multi-agent/
├── agent/
│   ├── graph.py           # LangGraph StateGraph definition
│   ├── supervisor.py      # Supervisor agent logic
│   ├── researcher.py      # Researcher agent + Tavily tool
│   ├── writer.py          # Writer agent
│   ├── critic.py          # Critic agent
│   ├── state.py           # AgentState TypedDict
│   └── tools.py           # Shared tools (search, calculator)
├── checkpointer/
│   └── sqlite_cp.py       # Persistent state across sessions
├── tests/
│   └── test_graph.py
├── main.py                # CLI entry point
├── app.py                 # Streamlit UI (optional)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🔑 Key Concepts Demonstrated

### 1. StateGraph with Conditional Routing
```python
from langgraph.graph import StateGraph, END
from agent.state import AgentState

graph = StateGraph(AgentState)
graph.add_node("supervisor", supervisor_node)
graph.add_node("researcher", researcher_node)
graph.add_node("writer", writer_node)
graph.add_node("critic", critic_node)

# Conditional edge — supervisor decides next step
graph.add_conditional_edges(
    "supervisor",
    route_to_agent,  # returns "researcher" | "writer" | "critic" | END
    {
        "researcher": "researcher",
        "writer": "writer",
        "critic": "critic",
        END: END,
    }
)
```

### 2. Human-in-the-Loop Checkpoint
```python
from langgraph.checkpoint.sqlite import SqliteSaver

memory = SqliteSaver.from_conn_string(":memory:")
graph = builder.compile(
    checkpointer=memory,
    interrupt_before=["critic"],  # pause before critic reviews
)
```

### 3. Persistent State (AgentState)
```python
from typing import TypedDict, Annotated, List
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    task: str
    messages: Annotated[List, add_messages]
    research_data: str
    draft: str
    critique: str
    final_output: str
    next_agent: str
```

---

## 🤝 Connect

Built by **Bhupesh V. Ther** — AI/ML Engineer | Pune, India

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2)](https://linkedin.com/in/bhupeshther)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717)](https://github.com/bhupeshther003)
