import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.pipeline import create_gate_rag

def run_gate_rag_cli():
    load_dotenv(override=True)
    print("🚀 [1/3] Initializing Gemini 1.5 Pro & Embeddings...")
    
    llm = ChatGoogleGenerativeAI(model="gemini-flash-lite-latest", temperature=0)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    # Sample text for your GATE-RAG induction
    raw_text = "Mayur is an M.Tech student at NIT Bhopal. He specializes in AI and previously interned at KPIT."
    
    print("📝 [2/3] Building FAISS Vectorstore (Stable Mode)...")
    try:
        # FAISS is purely in-memory; no Windows file-lock errors!
        vectorstore = FAISS.from_texts([raw_text], embeddings)
        print("✅ Vectorstore ready.")
    except Exception as e:
        print(f"❌ FAISS Crash: {e}")
        return

    print("🏗️ [3/3] Assembling GATE-RAG Graph & Invoking...")
    try:
        app = create_gate_rag(llm, vectorstore)
        
        # Test a query
        inputs = {"query": "Where did Mayur do his internship?", "raw_text": raw_text}
        result = app.invoke(inputs)
        
        print("\n" + "="*50)
        print("🎯 GATE-RAG RESPONSE:")
        print(result.get("final_answer", "No answer found."))
        print("="*50)
        
    except Exception as e:
        print(f"❌ Pipeline Execution Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_gate_rag_cli()