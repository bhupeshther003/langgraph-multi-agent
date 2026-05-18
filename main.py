"""main.py — CLI entry point for LangGraph Multi-Agent Supervisor"""

from agent.graph import build_graph


def main():
    graph = build_graph(persist=False)

    task = input("Enter your task: ").strip()
    if not task:
        task = "Research recent advances in RAG systems and write a 150-word summary."

    print("\n🚀 Starting multi-agent pipeline...\n")

    initial_state = {
        "task": task,
        "messages": [],
        "research_data": None,
        "draft": None,
        "critique": None,
        "final_output": None,
        "next_agent": None,
        "iteration": 0,
    }

    for step in graph.stream(initial_state):
        for agent, output in step.items():
            print(f"[{agent.upper()}] ✓")
            if "draft" in output:
                print(f"  → Draft preview: {str(output['draft'])[:120]}...")

    print("\n✅ Final Output:")
    print("-" * 60)
    # Retrieve final state
    final = graph.invoke(initial_state)
    print(final.get("final_output", "No output generated."))


if __name__ == "__main__":
    main()
