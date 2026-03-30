import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from src.pipeline import create_us_rag_v2

load_dotenv()

def test_us_rag():
    # 1. Setup Models
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # 2. Load Messy Data into a Local Vector Store
    # This simulates your "Blue Box" (Semantic Stream)
    messy_data = [
        "[08:15] Admin: Server A7 has a loose cable in Rack 4.",
        "[09:00] Maintenance: SSD swapped in unit B2.",
        "[10:30] Network error: Gateway timeout at 192.168.1.1.",
        "[11:00] Fixed loose cable on Server A7. System stabilized."
    ]
    vectorstore = Chroma.from_texts(messy_data, OpenAIEmbeddings())

    # 3. Initialize Pipeline
    app = create_us_rag_v2(llm, vectorstore)

    # 4. The "Stress Test" Query
    query = "What specific hardware issue was found in the morning and how was it resolved?"
    
    print(f"🚀 [Testing] Query: {query}")
    
    # Initial State
    inputs = {
        "query": query,
        "raw_text": "\n".join(messy_data) # Passing full text for the Architect
    }

    # 5. Run and Stream the Node Transitions
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"\n--- Node: {key} ---")
            # Print the most interesting parts of the state change
            if "synthetic_toc" in value:
                print(f"Generated {len(value['synthetic_toc'].entries)} Chapters.")
            if "final_answer" in value:
                print(f"Answer: {value['final_answer']}")

if __name__ == "__main__":
    test_us_rag()