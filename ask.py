import os
os.environ["HF_HUB_OFFLINE"] = "1"

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=emb)
retriever = db.as_retriever(search_kwargs={"k": 10})
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=6)


def ask(question):
    chunks = retriever.invoke(question)
    print("Pages used:", sorted({d.metadata["page_label"] for d in chunks}))
    for d in chunks:
        print(d.metadata["page_label"], "|", d.page_content[:80].replace("\n", " "))
    context = "\n\n".join(
        f"[Page {d.metadata['page_label']}] {d.page_content}" for d in chunks
    )
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say "I could not find this in the book."
Mention the page numbers you used.
Answer exactly what was asked. If the context describes a related concept instead, say so.
If the context only covers part of the answer, say which part is missing.

Context:
{context}

Question: {question}"""
    content = llm.invoke(prompt).content
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content)


print(ask("What is a vector space?"))