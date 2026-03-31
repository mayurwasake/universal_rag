import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from src.pipeline import create_gate_rag
import tempfile

load_dotenv()

st.set_page_config(
    page_title="🏛️ GATE-RAG Control Room",
    page_icon="🏛️",
    layout="wide"
)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "raw_text" not in st.session_state:
    st.session_state.raw_text = None
if "toc" not in st.session_state:
    st.session_state.toc = None

st.title("🏛️ GATE-RAG (Global Awareness & Topology-based Extraction)")
st.caption("A Hybrid RAG framework for high-precision retrieval using Structural Induction and Surgical Extraction.")

# Sidebar for Setup
with st.sidebar:
    st.header("1. Document Intake")
    # Add input for Gemini API Key if not in .env
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        api_key = st.text_input("Enter Gemini API Key", type="password")
    
    uploaded_file = st.file_uploader("Upload a document (.txt or .pdf)", type=["txt", "pdf"])
    
    if uploaded_file and not st.session_state.pipeline and api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
        with st.spinner("🏗️ Inducing Structure..."):
            # Handle File Loading
            file_extension = uploaded_file.name.split(".")[-1]
            if file_extension == "txt":
                raw_text = uploaded_file.read().decode("utf-8")
            else:
                with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                loader = PyPDFLoader(tmp_path)
                pages = loader.load()
                raw_text = "\n".join([p.page_content for p in pages])
                os.remove(tmp_path)

            # Initialize GATE-RAG with Gemini
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            
            # Simple chunking for vector store initialization
            chunks = [raw_text[i:i+1000] for i in range(0, len(raw_text), 800)]
            vectorstore = Chroma.from_texts(chunks, embeddings)
            
            # Build Graph
            app = create_gate_rag(llm, vectorstore)
            
            # Run initial Architect to build TOC
            initial_state = {"query": "Summarize document topology", "raw_text": raw_text}
            results = app.invoke(initial_state)
            
            st.session_state.pipeline = app
            st.session_state.raw_text = raw_text
            st.session_state.toc = results.get("synthetic_toc")
            st.success("✅ GATE-RAG Engine Online")

    if st.session_state.toc:
        st.divider()
        st.header("📂 Synthetic TOC (The Map)")
        for entry in st.session_state.toc.entries:
            with st.expander(f"{entry.chapter_id}: {entry.title}"):
                st.write(f"**Summary:** {entry.summary}")
                st.caption(f"Indices: {entry.start_char} - {entry.end_char}")

# Main Chat Interface
if st.session_state.pipeline:
    st.divider()
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "metadata" in message:
                with st.status("🔍 Trace Information"):
                    st.write(message["metadata"])

    # Chat Input
    if prompt := st.chat_input("Ask a question about your document..."):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate Response
        with st.chat_message("assistant"):
            cols = st.columns([2, 1])
            with st.status("🧠 GATE-RAG Reasoning...", expanded=True) as status:
                inputs = {
                    "query": prompt,
                    "raw_text": st.session_state.raw_text,
                    "synthetic_toc": st.session_state.toc
                }
                
                final_answer = ""
                trace_data = {}
                
                # Stream results to show internal node transitions
                for output in st.session_state.pipeline.stream(inputs):
                    for node_name, state_update in output.items():
                        st.write(f"**Transitioning via Node:** `{node_name}`")
                        if "selected_chapter_id" in state_update:
                            st.write(f"🎯 Navigator targeted Chapter: `{state_update['selected_chapter_id']}`")
                        if "is_verified" in state_update:
                            st.write(f"⚖️ Critic Verification: `{'PASS' if state_update['is_verified'] else 'FAIL (Using Fallback)'}`")
                
                # Get final result
                final_state = st.session_state.pipeline.invoke(inputs)
                final_answer = final_state.get("final_answer", "Sorry, I couldn't generate an answer.")
                
                trace_metadata = {
                    "Logical Path": final_state.get("selected_chapter_id"),
                    "Verified": final_state.get("is_verified"),
                    "Surgical Slice length": len(final_state.get("final_answer", ""))
                }
                status.update(label="✅ Answer Generated", state="complete")

            st.markdown(final_answer)
            st.session_state.messages.append({
                "role": "assistant", 
                "content": final_answer,
                "metadata": trace_metadata
            })
else:
    st.info("👈 Please upload a document in the sidebar to activate the GATE-RAG engine.")
