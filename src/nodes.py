import re
from typing import List, Optional
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from .models import SyntheticTOC, AgentState

class GlobalFilterNode:
    """Zone 1: The Intake - Narrowing down the documents for scale."""
    def __init__(self, texts: List[str]):
        # In a real-world scenario, this is a persistent DB. 
        # For the demo, we initialize a local Chroma instance.
        self.vectorstore = Chroma.from_texts(
            texts=texts, 
            embedding=OpenAIEmbeddings()
        )

    def __call__(self, state: AgentState):
        print("🔍 [Node: Global Filter] Scanning for relevance...")
        # Retrieves the top 3 most relevant chunks to focus reasoning power
        docs = self.vectorstore.similarity_search(state["query"], k=3)
        combined_text = "\n\n".join([d.page_content for d in docs])
        return {"raw_text": combined_text}

class DocumentArchitectNode:
    """Zone 2: Two-Tier Structural Induction."""
    def __init__(self, model):
        self.model = model
        self.structured_model = model.with_structured_output(SyntheticTOC)

    def __call__(self, state: AgentState):
        print("🏗️  [Node: Architect] Inducing Structure...")
        text = state["raw_text"]
        
        # TIER 1: Sliding Window Summarization (Low cost, broad context)
        chunks = [text[i:i+2000] for i in range(0, len(text), 1500)]
        tier1_summaries = []
        for chunk in chunks:
            res = self.model.invoke(f"Summarize the key topics in this block in one short sentence: {chunk}")
            tier1_summaries.append(res.content)
        
        # TIER 2: Build TOC from Summaries (High reasoning)
        # We ask the LLM to group summaries and define character-level indices.
        summaries_str = "\n".join(tier1_summaries)
        prompt = f"""
        Using the following summaries of a document, induce a logical 'Synthetic Table of Contents'.
        Divide the text into logical chapters. For each, provide:
        - A Chapter ID (e.g., C1)
        - A descriptive Title
        - A summary of facts
        - Estimated character start and end indices.
        
        SUMMARIES:
        {summaries_str}
        
        PREVIEW (First 500 chars): {text[:500]}
        """
        toc = self.structured_model.invoke(prompt)
        return {"synthetic_toc": toc}

class SpeculativeSearchNode:
    """Zone 3: The Semantic Path Scout (Parallel Branch)."""
    def __init__(self, vectorstore):
        # We reuse the vectorstore from the filter for parallel search
        self.vectorstore = vectorstore

    def __call__(self, state: AgentState):
        print("🚀 [Node: Speculative Search] Finding 'vibe' matches...")
        docs = self.vectorstore.similarity_search(state["query"], k=2)
        vibe_context = "\n".join([d.page_content for d in docs])
        return {"vector_context": vibe_context}

class LogicalNavigatorNode:
    """Zone 3: Cognitive Navigation (Parallel Branch)."""
    def __init__(self, model):
        self.model = model

    def __call__(self, state: AgentState):
        print("🧭 [Node: Navigator] Reasoning over Synthetic TOC...")
        toc = state["synthetic_toc"]
        toc_entries = "\n".join([f"{e.chapter_id}: {e.title} - {e.summary}" for e in toc.entries])
        
        prompt = f"""
        Identify the single Chapter ID from the TOC most likely to answer the query.
        QUERY: {state['query']}
        TOC:
        {toc_entries}
        
        Return ONLY the Chapter ID.
        """
        response = self.model.invoke(prompt)
        selected_id = response.content.strip()
        return {"selected_chapter_id": selected_id}

class SurgicalSurgeonNode:
    """Zone 4: Precision Extraction."""
    def __init__(self, model):
        self.model = model

    def __call__(self, state: AgentState):
        selected_id = state["selected_chapter_id"]
        toc = state["synthetic_toc"]
        
        # Find entry metadata
        target = next((e for e in toc.entries if e.chapter_id == selected_id), toc.entries[0])
        
        print(f"📍 [Node: Surgeon] Performing surgical slice from {target.title}...")
        
        # SURGICAL SLICE: Using indices ensures 0% noise from other chapters.
        snippet = state["raw_text"][target.start_char : target.end_char]
        
        prompt = f"Answer the query using ONLY the provided text. Query: {state['query']}\n\nText: {snippet}"
        response = self.model.invoke(prompt)
        return {"final_answer": response.content}

class VerificationCriticNode:
    """Zone 5: The Quality Gatekeeper (Self-Correction)."""
    def __init__(self, model):
        self.model = model

    def __call__(self, state: AgentState):
        print("⚖️  [Node: Critic] Verifying Reasoned Answer vs. Semantic Vibe...")
        
        prompt = f"""
        Compare the 'Reasoned Answer' against the 'Vector Context' to verify accuracy.
        QUERY: {state['query']}
        REASONED ANSWER: {state['final_answer']}
        VECTOR CONTEXT: {state['vector_context']}
        
        If the answer is factually supported, return 'YES'. Otherwise return 'NO'.
        """
        response = self.model.invoke(prompt)
        is_verified = "YES" in response.content.upper()
        
        if is_verified:
            print("✅ [Critic] Verification Passed.")
        else:
            print("🔄 [Critic] Verification Failed. Initiating Fallback.")
            
        return {"is_verified": is_verified}