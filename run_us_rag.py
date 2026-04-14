import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from src.pipeline import create_gate_rag

load_dotenv()

def test_gate_rag():
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    messy_data = [
        "[08:15] Admin: Server A7 has a loose cable in Rack 4.",
        "[09:00] Maintenance: SSD swapped in unit B2.",
        "[10:30] Network error: Gateway timeout at 192.168.1.1.",
        "[11:00] Fixed loose cable on Server A7. System stabilized."
    ]
    vectorstore = Chroma.from_texts(messy_data, HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))

    app = create_gate_rag(llm, vectorstore)

    query = "What specific hardware issue was found in the morning and how was it resolved?"
    print(f"\n🏛️ [GATE-RAG] Query: {query}\n" + "="*50)
    
    inputs = {
        "query": query,
        "raw_text": "\n".join(messy_data)
    }

    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"\n--- Transitioning via Node: {key} ---")
            if "final_answer" in value and key in ["critic", "fallback", "surgeon"]:
                pass

    final_state = app.invoke(inputs)
    print("\n" + "="*50)
    print(f"🎯 FINAL PRECISE ANSWER:\n{final_state.get('final_answer')}")
    print("="*50 + "\n")

if __name__ == "__main__":
    test_gate_rag()
