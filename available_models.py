import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

print("📋 Your Authorized Model Strings:")
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        # We need the string AFTER 'models/'
        print(f"-> {m.name.replace('models/', '')}")