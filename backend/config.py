import os

GROQ_MODEL = "openai/gpt-oss-120b"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHROMA_COLLECTION_NAME = "engineering_documents"

CHROMA_PERSIST_DIRECTORY = "./chroma_db"

CHUNK_SIZE = 800

CHUNK_OVERLAP = 150

TOP_K = 4