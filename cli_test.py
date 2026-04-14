import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from src.pipeline import create_gate_rag

def run_gate_rag_cli():
    load_dotenv(override=True)
    print("🚀 [1/3] Initializing Gemini 1.5 Pro & Embeddings...")
    
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Sample text for your GATE-RAG induction
    raw_text = """Shivaji was born in the hill-fort of Shivneri, near Junnar, which is now in Pune district. Scholars disagree on his date of birth; the Government of Maharashtra lists 19 February as a holiday commemorating Shivaji's birth (Shivaji Jayanti).[a][26][27] Shivaji was named after a local deity, the Goddess Shivai Devi.[28][29]

Shivaji belonged to a Maratha family of the Bhonsle clan.[30] Shivaji's father, Shahaji Bhonsle, was a Maratha general who served the Deccan Sultanates.[31] His mother was Jijabai, the daughter of Lakhuji Jadhavrao of Sindhkhed, a Mughal-aligned sardar claiming descent from a Yadava royal family of Devagiri.[32][33] His paternal grandfather Maloji (1552–1597) was an influential general of Ahmadnagar Sultanate, and was awarded the epithet of "Raja". He was given deshmukhi rights of Pune, Supe, Chakan, and Indapur to provide for military expenses. He was also given Shivneri fort for his family's residence (c. 1590).[34][35]

At the time of Shivaji's birth, power in the Deccan was shared by three Islamic sultanates: Bijapur, Ahmednagar, Golkonda; and the Mughal Empire. Shahaji often changed his loyalty between the Nizamshahi of Ahmadnagar, the Adilshahi of Bijapur and the Mughals, but always kept his jagir (fiefdom) at Pune and his small army."""
    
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
        inputs = {"query": "Where does Shivaji's mother belongs to ?", "raw_text": raw_text}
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