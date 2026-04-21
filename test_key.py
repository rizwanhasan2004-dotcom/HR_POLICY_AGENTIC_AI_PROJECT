import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GROQ_API_KEY")
print(f"Testing key: {key[:10]}...")

try:
    llm = ChatGroq(model="llama3-8b-8192", groq_api_key=key)
    res = llm.invoke("Hi")
    print(f"SUCCESS: {res.content}")
except Exception as e:
    print(f"FAILED: {str(e)}")
