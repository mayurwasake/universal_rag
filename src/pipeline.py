from langgraph.graph import StateGraph, END
from .nodes import (
    GlobalFilterNode, DocumentArchitectNode, LogicalNavigatorNode, 
    SpeculativeSearchNode, SurgicalSurgeonNode, VerificationCriticNode,
    SemanticFallbackNode
)
from .models import AgentState

def create_gate_rag(llm, vectorstore):
    workflow = StateGraph(AgentState)

    workflow.add_node("global_filter", GlobalFilterNode(vectorstore))
    workflow.add_node("architect", DocumentArchitectNode(llm))
    workflow.add_node("navigator", LogicalNavigatorNode(llm))
    workflow.add_node("speculative_search", SpeculativeSearchNode(vectorstore))
    workflow.add_node("surgeon", SurgicalSurgeonNode(llm))
    workflow.add_node("critic", VerificationCriticNode(llm))
    workflow.add_node("fallback", SemanticFallbackNode(llm))

    workflow.set_entry_point("global_filter")
    workflow.add_edge("global_filter", "architect")

    # Parallel Branching
    workflow.add_edge("architect", "navigator")
    workflow.add_edge("architect", "speculative_search")

    # Join paths
    workflow.add_edge("navigator", "surgeon")
    workflow.add_edge("speculative_search", "surgeon")
    
    workflow.add_edge("surgeon", "critic")

    # Conditional logic based on critic's verification
    def critic_router(state: AgentState):
        if state.get("is_verified", False):
            return "verified"
        return "failed"

    workflow.add_conditional_edges(
        "critic",
        critic_router,
        {
            "verified": END,
            "failed": "fallback"
        }
    )
    workflow.add_edge("fallback", END)

    return workflow.compile()
