import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

# LangChain & Gemini Imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader

# Internal Project Imports
from src.pipeline import create_gate_rag

# ==========================================
# 1. ENVIRONMENT & CONFIGURATION
# ==========================================
def initialize_environment():
    """Loads environment variables and validates the API key."""
    # Ensure .env is read from the root directory
    load_dotenv(override=True)
    api_key = os.getenv("GOOGLE_API_KEY")
    
    if not api_key:
        st.error("⚠️ GOOGLE_API_KEY missing. Please check your .env file (UTF-8 encoding).")
        st.stop()
    
    return api_key

# ==========================================
# 2. CORE PROCESSING LOGIC (Cached)
# ==========================================
@st.cache_resource
def get_rag_engine(_llm, _vectorstore):
    """Initializes and caches the LangGraph pipeline."""
    return create_gate_rag(_llm, _vectorstore)

def process_uploaded_file(uploaded_file):
    """
    Handles PDF/TXT loading with robust error logging and resource cleanup.
    """
    tmp_path = None # Track path for guaranteed cleanup
    try:
        file_extension = uploaded_file.name.split(".")[-1].lower()
        
        if file_extension == "txt":
            # Using 'ignore' for errors to prevent crashes on weird characters
            return uploaded_file.read().decode("utf-8", errors="ignore")
        
        elif file_extension == "pdf":
            # Create temp file safely
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            
            # Load and extract text
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
            text_content = "\n".join([p.page_content for p in pages])
            
            return text_content
            
    except Exception as e:
        import traceback
        # CRITICAL: Write the error to a file because the terminal closes too fast
        with open("CRASH_REPORT.txt", "a", encoding="utf-8") as f:
            f.write("\n" + "="*30 + " CRASH DETECTED " + "="*30 + "\n")
            f.write(f"Error Message: {str(e)}\n")
            f.write(traceback.format_exc())
        
        st.error(f"❌ Fatal error during file processing. Details saved to 'CRASH_REPORT.txt'")
        return None
        
    finally:
        # Best Practice: Always clean up the temp file, even if an error occurred
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass # Prevent secondary crashes during cleanup

# ==========================================
# 3. UI LAYOUT & STATE MANAGEMENT
# ==========================================
def init_session_state():
    """Ensures all session variables are initialized."""
    defaults = {
        "messages": [],
        "pipeline": None,
        "raw_text": None,
        "toc": None,
        "processed": False
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

def main():
    st.set_page_config(page_title="🏛️ GATE-RAG Control Room", layout="wide")
    init_session_state()
    api_key = initialize_environment()

    st.title("🏛️ GATE-RAG")
    st.caption("Hybrid RAG framework: Structural Induction & Surgical Extraction.")

    # --- SIDEBAR: DOCUMENT INTAKE ---
    with st.sidebar:
        st.header("1. Document Intake")
        uploaded_file = st.file_uploader("Upload .txt or .pdf", type=["txt", "pdf"])
        
        if uploaded_file and not st.session_state.processed:
            with st.spinner("🏗️ Building Topology..."):
                raw_text = process_uploaded_file(uploaded_file)
                
                if raw_text:
                    # Setup Models
                    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
                    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                    
                    # Setup Vector Store
                    chunks = [raw_text[i:i+1000] for i in range(0, len(raw_text), 800)]
                    #vectorstore = Chroma.from_texts(chunks, embeddings)
                    vectorstore = Chroma.from_texts(
                    texts=chunks, 
                    embedding=embeddings,
                    collection_name="gate_rag_temp"
                    )
                    
                    # Initialize Pipeline
                    app = get_rag_engine(llm, vectorstore)
                    
                    # Build Initial Topology (TOC)
                    results = app.invoke({"query": "Summarize topology", "raw_text": raw_text})
                    
                    # Update State
                    st.session_state.raw_text = raw_text
                    st.session_state.pipeline = app
                    st.session_state.toc = results.get("synthetic_toc")
                    st.session_state.processed = True
                    st.rerun()

    # --- MAIN UI: TOC & CHAT ---
    if st.session_state.processed:
        # Display TOC
        if st.session_state.toc:
            with st.expander("📂 Document Topology Map"):
                for entry in st.session_state.toc.entries:
                    st.write(f"**{entry.chapter_id}**: {entry.title}")
        
        st.divider()
        
        # Chat History
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat Input
        if prompt := st.chat_input("Ask about the document..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.status("🧠 Reasoning...", expanded=False) as status:
                    inputs = {
                        "query": prompt,
                        "raw_text": st.session_state.raw_text,
                        "synthetic_toc": st.session_state.toc
                    }
                    
                    # Execute Pipeline
                    final_state = st.session_state.pipeline.invoke(inputs)
                    answer = final_state.get("final_answer", "Error generating response.")
                    status.update(label="✅ Reasoning Complete", state="complete")
                
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

if __name__ == "__main__":
    main()