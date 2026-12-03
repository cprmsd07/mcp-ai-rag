import shutil
shutil.rmtree("db", ignore_errors=True)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

docs = PyPDFLoader(r"C:\Users\cpran\Downloads\mml-book.pdf").load()[15:75]
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
print("Chunks:", len(chunks))
print(chunks[10].page_content[:200])

emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vec = emb.embed_query("gradient descent")
print("Vector length:", len(vec))
print("First 5 numbers:", vec[:5])

db = Chroma.from_documents(chunks, emb, persist_directory="db")
print("Stored:", db._collection.count())