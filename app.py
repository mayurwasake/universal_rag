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
    
    uploaded_file = st.file_uploader("Upload a document (.txt or .pdf)", type=["txt", "pdf"])
    
    # Process file if uploaded - using Key from .env
    if uploaded_file and not st.session_state.pipeline:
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

            # Force reload of environment variables
            from dotenv import load_dotenv as reload_dotenv
            reload_dotenv(override=True)
            
            api_key = os.getenv("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            
            # Absolute path check for .env
            if not api_key:
                env_path = os.path.join(os.getcwd(), ".env")
                if os.path.exists(env_path):
                    with open(env_path, "r") as f:
                        for line in f:
                            if "GOOGLE_API_KEY" in line:
                                parts = line.split("=", 1)
                                if len(parts) > 1:
                                    api_key = parts[1].strip().strip('"').strip("'")
                                    os.environ["GOOGLE_API_KEY"] = api_key
                                    break

            if not api_key:
                st.error("❌ GOOGLE_API_KEY not found in .env file. Please add it to continue.")
                st.stop()
            
            # Explicitly set the environment variable for the libraries
            os.environ["GOOGLE_API_KEY"] = api_key

            # Initialize GATE-RAG with Gemini
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0, google_api_key=api_key)
            embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
            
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
            st.rerun() 
            
    if st.session_state.pipeline:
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
    
    # Create a container for the chat history
    chat_container = st.container()

    def process_query(prompt):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display response generation
        with st.chat_message("assistant"):
            with st.status("🧠 GATE-RAG Reasoning...", expanded=True) as status:
                inputs = {
                    "query": prompt,
                    "raw_text": st.session_state.raw_text,
                    "synthetic_toc": st.session_state.toc
                }
                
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

    # Display chat history in the container
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "metadata" in message:
                    with st.status("🔍 Trace Information"):
                        st.write(message["metadata"])

    # Chat Input
    if prompt := st.chat_input("Ask a question about your document..."):
        # Refresh the container logic by simply executing the processing
        process_query(prompt)
        # Force a rerun to update the chat display properly if needed
        # st.rerun() 
else:
    st.info("👈 Please upload a document in the sidebar to activate the GATE-RAG engine.")
