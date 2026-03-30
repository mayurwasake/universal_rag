from langgraph.graph import StateGraph, END
from .nodes import DocumentArchitectNode, LogicalNavigator, SurgicalSurgeon, VerificationCritic, SpeculativeSearchNode, GlobalFilterNode

def create_us_rag_v2(llm, initial_data: List[str]):
    workflow = StateGraph(AgentState)

    # 1. Define Nodes
    workflow.add_node("global_filter", GlobalFilterNode(initial_data))
    workflow.add_node("architect", DocumentArchitectNode(llm))
    workflow.add_node("navigator", LogicalNavigator(llm))
    workflow.add_node("speculative_search", SpeculativeSearchNode())
    workflow.add_node("surgeon", SurgicalSurgeon(llm))
    workflow.add_node("critic", VerificationCritic(llm))

    # 2. Build the Flow (The Diagram Logic)
    workflow.set_entry_point("global_filter")
    workflow.add_edge("global_filter", "architect")

    # PARALLEL BRANCHING:
    # Architect triggers BOTH Navigator and Speculative Search
    workflow.add_edge("architect", "navigator")
    workflow.add_edge("architect", "speculative_search")

    # Both parallel paths must join at the Surgeon (or Critic)
    # For simplicity in v2.0, we join at the Surgeon
    workflow.add_edge("navigator", "surgeon")
    workflow.add_edge("speculative_search", "surgeon")

    workflow.add_edge("surgeon", "critic")
    workflow.add_edge("critic", END)

    return workflow.compile()