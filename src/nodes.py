import re
from typing import List, Optional
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from .models import SyntheticTOC, AgentState

class GlobalFilterNode:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def __call__(self, state: AgentState):
        print("🔍 [Node: Global Filter] Scanning for relevance...")
        docs = self.vectorstore.similarity_search(state["query"], k=3)
        combined_text = "\n\n".join([d.page_content for d in docs])
        return {"raw_text": combined_text}

class DocumentArchitectNode:
    def __init__(self, model):
        self.model = model
        self.structured_model = model.with_structured_output(SyntheticTOC)

    def __call__(self, state: AgentState):
        print("🏗️  [Node: Architect] Inducing Structure...")
        text = state.get("raw_text", "")
        
        chunks = [text[i:i+2000] for i in range(0, len(text), 1500)]
        tier1_summaries = []
        for chunk in chunks:
            res = self.model.invoke(f"Summarize the key topics in this block in one short sentence: {chunk}")
            tier1_summaries.append(res.content)
        
        summaries_str = "\n".join(tier1_summaries)
        prompt = f'''
        Using the following summaries of a document, induce a logical 'Synthetic Table of Contents'.
        Divide the text into logical chapters. For each, provide:
        - A Chapter ID (e.g., C1)
        - A descriptive Title
        - A summary of facts
        - Estimated character start and end indices.
        
        SUMMARIES:
        {summaries_str}
        
        PREVIEW (First 500 chars): {text[:500]}
        '''
        
        try:
            toc = self.structured_model.invoke(prompt)
        except Exception:
            # Fallback if structure fails
            from .models import TOCEntry
            fallback_entry = TOCEntry(chapter_id="C1", title="Main", summary="Main section", start_char=0, end_char=len(text))
            toc = SyntheticTOC(entries=[fallback_entry], topology="flat")
            
        return {"synthetic_toc": toc}

class SpeculativeSearchNode:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def __call__(self, state: AgentState):
        print("🚀 [Node: Speculative Search] Finding 'vibe' matches...")
        docs = self.vectorstore.similarity_search(state["query"], k=2)
        vibe_context = "\n".join([d.page_content for d in docs])
        return {"vector_context": vibe_context}

class LogicalNavigatorNode:
    def __init__(self, model):
        self.model = model

    def __call__(self, state: AgentState):
        print("🧭 [Node: Navigator] Reasoning over Synthetic TOC...")
        toc = state["synthetic_toc"]
        toc_entries = "\n".join([f"{e.chapter_id}: {e.title} - {e.summary}" for e in toc.entries])
        
        prompt = f'''
        Identify the single Chapter ID from the TOC most likely to answer the query.
        QUERY: {state["query"]}
        TOC:
        {toc_entries}
        
        Return ONLY the Chapter ID.
        '''
        response = self.model.invoke(prompt)
        selected_id = response.content.strip()
        return {"selected_chapter_id": selected_id}

class SurgicalSurgeonNode:
    def __init__(self, model):
        self.model = model

    def __call__(self, state: AgentState):
        selected_id = state.get("selected_chapter_id", "C1")
        toc = state.get("synthetic_toc")
        raw_text = state.get("raw_text", "")
        
        target = next((e for e in toc.entries if e.chapter_id == selected_id), toc.entries[0])
        print(f"📍 [Node: Surgeon] Performing surgical slice from {target.title}...")
        
        start = max(0, target.start_char)
        end = min(len(raw_text), target.end_char)
        if end <= start:
            end = len(raw_text)
            
        snippet = raw_text[start:end]
        
        prompt = f"Answer the query using ONLY the provided text. Query: {state['query']}\n\nText: {snippet}"
        response = self.model.invoke(prompt)
        return {"final_answer": response.content}

class VerificationCriticNode:
    def __init__(self, model):
        self.model = model

    def __call__(self, state: AgentState):
        print("⚖️  [Node: Critic] Verifying Reasoned Answer vs. Semantic Vibe...")
        prompt = f'''
        Compare the 'Reasoned Answer' against the 'Vector Context' to verify accuracy.
        QUERY: {state["query"]}
        REASONED ANSWER: {state["final_answer"]}
        VECTOR CONTEXT: {state["vector_context"]}
        
        If the answer is factually supported and effectively answers the query without hallucinations, return 'YES'. Otherwise return 'NO'.
        '''
        response = self.model.invoke(prompt)
        is_verified = "YES" in response.content.upper()
        
        if is_verified:
            print("✅ [Critic] Verification Passed.")
        else:
            print("🔄 [Critic] Verification Failed. Initiating Fallback.")
            
        return {"is_verified": is_verified}

class SemanticFallbackNode:
    def __init__(self, model):
        self.model = model
        
    def __call__(self, state: AgentState):
        print("🛡️ [Node: Fallback] Using Vector Context to generate final answer...")
        prompt = f"Answer the query using ONLY the provided vector context. Query: {state['query']}\n\nContext: {state['vector_context']}"
        response = self.model.invoke(prompt)
        return {"final_answer": response.content}
