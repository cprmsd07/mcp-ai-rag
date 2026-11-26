import os
from dotenv import load_dotenv

load_dotenv()
print("Key loaded:", bool(os.getenv("GOOGLE_API_KEY")))

from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")
resp = llm.invoke("Say hello in one line")
print(resp.content[0]["text"])