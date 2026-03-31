import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()
print("🧪 Testing Gemini Embedding API...")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

try:
    vector = embeddings.embed_query("Hello Mayur, let's see if this works.")
    print(f"✅ SUCCESS! Generated vector of length: {len(vector)}")
    print("The problem is NOT the Google API. It is the ChromaDB library.")
except Exception as e:
    print(f"❌ API CRASHED: {e}")