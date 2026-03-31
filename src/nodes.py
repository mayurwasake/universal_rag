import re
from typing import List, Optional, Union
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from .models import SyntheticTOC, AgentState

class GlobalFilterNode:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def __call__(self, state: AgentState):
        print("🔍 [Node: Global Filter] Scanning for relevance...")
        
        # Defensive Check: Ensure vectorstore exists
        if self.vectorstore is None:
            print("⚠️ Warning: Vectorstore is missing. Skipping similarity search.")
            return {"raw_text": state.get("raw_text", "")}

        try:
            # Perform Search
            docs = self.vectorstore.similarity_search(state["query"], k=3)
            combined_text = "\n\n".join([d.page_content for d in docs])
            return {"raw_text": combined_text}
        except Exception as e:
            print(f"❌ Search Error: {e}")
            return {"raw_text": state.get("raw_text", "")}

class DocumentArchitectNode:
    def __init__(self, model):
        self.model = model
        # Pre-bind the structured output for better performance
        self.structured_model = model.with_structured_output(SyntheticTOC)

    def _extract_text(self, content: Union[str, list]) -> str:
        """Helper to safely extract string text from Gemini's response content."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            # Join multiple parts (text blocks) into a single string
            parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(item["text"])
                else:
                    parts.append(str(item))
            return " ".join(parts)
        return str(content)

    def __call__(self, state):
        print("🏗️  [Node: Architect] Inducing Structure...")
        text = state.get("raw_text", "")
        
        # Professional Chunking: Overlapping chunks for better context awareness
        chunk_size = 2000
        overlap = 500
        chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]
        
        tier1_summaries = []
        
        # Tier 1: Local Summarization (Structural Induction)
        for i, chunk in enumerate(chunks):
            try:
                res = self.model.invoke(f"Summarize the key topics in this block in one short sentence: {chunk}")
                # FIX: Safely extract string content
                clean_content = self._extract_text(res.content)
                tier1_summaries.append(clean_content)
            except Exception as e:
                print(f"⚠️ Warning: Failed to summarize chunk {i}: {e}")
                continue

        # Join the summaries into a clean string for the global induction phase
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
            # Tier 2: Global Topology Mapping
            toc = self.structured_model.invoke(prompt)
            print("✅ Topology Induced Successfully.")
        except Exception as e:
            # Fallback with error logging to our CRASH_REPORT.txt
            print(f"❌ Structured Induction Failed: {e}")
            with open("CRASH_REPORT.txt", "a") as f:
                f.write(f"\nArchitect Node Fallback Triggered: {str(e)}")
            
            fallback_entry = TOCEntry(
                chapter_id="C1", 
                title="Full Document", 
                summary="Auto-generated fallback due to structural parsing error.", 
                start_char=0, 
                end_char=len(text)
            )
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
        
        # Build the prompt for navigation
        prompt = f"""
        Given the following Table of Contents and the User Query, identify which Chapter ID (e.g., C1) contains the answer.
        Respond ONLY with the ID.
        
        QUERY: {state['query']}
        TOC: {state['synthetic_toc']}
        """
        
        try:
            response = self.model.invoke(prompt)
            
            # --- THE FIX ---
            # Instead of response.content.strip(), we handle the list/string case safely
            content = response.content
            if isinstance(content, list):
                # Extract text parts from the list
                raw_id = " ".join([part['text'] if isinstance(part, dict) and 'text' in part else str(part) for part in content])
            else:
                raw_id = str(content)
                
            selected_id = raw_id.strip()
            # ----------------
            
            print(f"🎯 Navigator targeted Chapter: `{selected_id}`")
            return {"selected_chapter_id": selected_id}
            
        except Exception as e:
            print(f"⚠️ Navigator failed: {e}")
            return {"selected_chapter_id": "C1"} # Safe fallback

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
