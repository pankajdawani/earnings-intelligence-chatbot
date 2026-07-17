

import os
import chromadb
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

HUGGINGFACE_MODEL = os.getenv("HUGGINGFACE_MODEL")
CHROMA_DB_PATH = "./chroma_db"


def create_vectorstore(chunks):
    """Create ChromaDB vector store from document chunks"""

    print("Loading HuggingFace embedding model...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=HUGGINGFACE_MODEL
    )

    print("Creating ChromaDB vector store...")
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        client=client,
        collection_name="earnings_intelligence"
    )

    print(f"Vector store created!")
    print(f"Total vectors stored: {vectorstore._collection.count()}")
    print(f"Saved to {CHROMA_DB_PATH}")
    return vectorstore


def load_vectorstore():
    """Load existing ChromaDB vector store from disk"""

    print("Loading existing vector store...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=HUGGINGFACE_MODEL
    )

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    vectorstore = Chroma(
        client=client,
        collection_name="earnings_intelligence",
        embedding_function=embedding_model
    )

    print(f"Vector store loaded — {vectorstore._collection.count()} vectors")
    return vectorstore
