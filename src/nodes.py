import re
import os
from typing import List, Optional, Union
from .models import SyntheticTOC, AgentState, TOCEntry

# ==========================================
# CENTRAL UTILITY: Handle Gemini API Lists
# ==========================================
def get_clean_text(content: Union[str, list]) -> str:
    """
    Standardizes Gemini 2026 API responses. 
    Converts list of content blocks or plain strings into a clean text string.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content)

# ==========================================
# NODES
# ==========================================

class GlobalFilterNode:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def __call__(self, state: AgentState):
        print("🔍 [Node: Global Filter] Scanning for relevance...")
        if self.vectorstore is None:
            return {"raw_text": state.get("raw_text", "")}

        try:
            # Search FAISS/Chroma for the most relevant context
            docs = self.vectorstore.similarity_search(state["query"], k=3)
            combined_text = "\n\n".join([d.page_content for d in docs])
            return {"raw_text": combined_text}
        except Exception as e:
            print(f"❌ Search Error: {e}")
            return {"raw_text": state.get("raw_text", "")}

class DocumentArchitectNode:
    def __init__(self, model):
        self.model = model
        self.structured_model = model.with_structured_output(SyntheticTOC)

    def __call__(self, state: AgentState):
        print("🏗️  [Node: Architect] Inducing Structure...")
        text = state.get("raw_text", "")
        
        # Overlapping chunks for structural context
        chunk_size, overlap = 2000, 500
        chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]
        
        tier1_summaries = []
        for i, chunk in enumerate(chunks[:2]): # Limit chunks for speed in demo
            try:
                res = self.model.invoke(f"Summarize the key topics in this block: {chunk}")
                tier1_summaries.append(get_clean_text(res.content))
            except: continue

        summaries_str = "\n".join(tier1_summaries)
        prompt = f'''
            Analyze the provided summaries and induce a logical 'Synthetic Table of Contents' for this document.
            Identify the distinct logical sections (Segments). For each, provide:
            - An ID (e.g., S1, S2)
            - A descriptive Title representing the core theme
            - A brief summary of facts contained in that section
            - Accurate character start and end indices.
            
            SUMMARIES: {summaries_str}
            '''
        
        try:
            toc = self.structured_model.invoke(prompt)
            print("✅ Topology Induced.")
        except Exception as e:
            print(f"❌ Structural Induction Failed: {e}")
            fallback = TOCEntry(chapter_id="C1", title="Full Doc", summary="Fallback", start_char=0, end_char=len(text))
            toc = SyntheticTOC(entries=[fallback], topology="flat")
            
        return {"synthetic_toc": toc}

class SpeculativeSearchNode:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def __call__(self, state: AgentState):
        print("🚀 [Node: Speculative Search] Finding 'vibe' matches...")
        if self.vectorstore is None:
            return {"vector_context": ""}
        docs = self.vectorstore.similarity_search(state["query"], k=2)
        vibe_context = "\n".join([d.page_content for d in docs])
        return {"vector_context": vibe_context}

class LogicalNavigatorNode:
    def __init__(self, model):
        self.model = model

    def __call__(self, state: AgentState):
        print("🧭 [Node: Navigator] Reasoning over Synthetic TOC...")
        prompt = f"""
        You are a professional Document Navigator. 
        Review the Table of Contents below and the User Query.
        Identify the ID of the section most likely to contain the specific details required to answer the query.
        
        TABLE OF CONTENTS:
        {state['synthetic_toc']}
        
        USER QUERY: 
        "{state['query']}"
        
        Respond ONLY with the selected ID (e.g., S3). If no single section is perfect, pick the most relevant one.
        """        
        try:
            response = self.model.invoke(prompt)
            selected_id = get_clean_text(response.content).strip()
            print(f"🎯 Navigator targeted: `{selected_id}`")
            return {"selected_chapter_id": selected_id}
        except Exception as e:
            print(f"⚠️ Navigator Error: {e}")
            return {"selected_chapter_id": "C1"}

class SurgicalSurgeonNode:
    def __init__(self, model):
        self.model = model

    def __call__(self, state: AgentState):
        selected_id = state.get("selected_chapter_id")
        toc = state.get("synthetic_toc")
        raw_text = state.get("raw_text", "")
        
        # Find the target segment by ID
        target = next((e for e in toc.entries if e.chapter_id == selected_id), toc.entries[0])
        print(f"📍 [Node: Surgeon] Extracting from Segment: {target.title}...")
        
        # Extracting the precise slice
        snippet = raw_text[max(0, target.start_char):min(len(raw_text), target.end_char)]
        
        prompt = f"""
        Answer the user query based strictly on the provided document segment. 
        If the answer isn't there, state that the information is missing.
        
        QUERY: {state['query']}
        SEGMENT CONTEXT: 
        {snippet}
        """

        response = self.model.invoke(prompt)
        return {"final_answer": get_clean_text(response.content)}

class VerificationCriticNode:
    def __init__(self, model):
        self.model = model

    def __call__(self, state: AgentState):
        print("⚖️  [Node: Critic] Verifying Answer...")
        prompt = f"Does this answer factualy match the context? YES or NO.\nAns: {state['final_answer']}\nCtx: {state['vector_context']}"
        
        response = self.model.invoke(prompt)
        # FIX: Clean the list response before calling .upper()
        verdict = get_clean_text(response.content).upper()
        is_verified = "YES" in verdict
        
        print(f"⚖️  Verification: {'PASSED' if is_verified else 'FAILED'}")
        return {"is_verified": is_verified}

class SemanticFallbackNode:
    def __init__(self, model):
        self.model = model
        
    def __call__(self, state: AgentState):
        print("🛡️ [Node: Fallback] Generating from Vector Context...")
        prompt = f"Answer using vector context only: {state['query']}\n\nContext: {state['vector_context']}"
        response = self.model.invoke(prompt)
        return {"final_answer": get_clean_text(response.content)}