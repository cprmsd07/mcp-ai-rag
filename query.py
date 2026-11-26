import os
os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=emb)

question = "A vector space is a set with two operations, addition and scalar multiplication"
for d, score in db.similarity_search_with_score(question, k=8):
    print("Page:", d.metadata["page_label"], "| distance:", round(score, 3))
    print(d.page_content[:150].replace("\n", " "))
    print("---")