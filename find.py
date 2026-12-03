import os
os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=emb)

data = db.get()
for text, meta in zip(data["documents"], data["metadatas"]):
    if "Definition 2.9" in text:
        print("Page", meta["page_label"], "has Definition 2.9")
        print(text[:200].replace("\n", " "))
        print("---")

question = "What is a vector space?"
results = db.similarity_search_with_score(question, k=60)
for rank, (d, score) in enumerate(results, 1):
    if "Definition 2.9" in d.page_content:
        print("Definition chunk rank:", rank, "| distance:", round(score, 3))