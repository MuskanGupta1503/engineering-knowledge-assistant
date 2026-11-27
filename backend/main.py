
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Request
)
from pathlib import Path
from collections import Counter
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import chromadb
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq

import os

from ingestion.pipeline import ingest_file
from rag.graph import build_rag_graph, rewrite_query
from rag.memory import (
    save_message,
    format_chat_history
)


# --------------------------------------------------
# 1. FASTAPI APPLICATION AND RATE LIMITER
# --------------------------------------------------

app = FastAPI(
    title="Engineering Knowledge Assistant",
    description="AI-powered engineering documentation assistant",
    version="1.0"
)

limiter = Limiter(key_func=get_remote_address)

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. REQUEST MODEL
# --------------------------------------------------

class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)


# --------------------------------------------------
# 3. INITIALIZE MODELS AND DATABASE
# --------------------------------------------------

if not os.environ.get("GEMINI_API_KEY"):
    raise RuntimeError("Gemini API key is not configured.")

embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.environ["GEMINI_API_KEY"]
)

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="engineering_documents"
)

if not os.environ.get("GROQ_API_KEY"):
    raise RuntimeError("Groq API key is not configured.")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

rag_app = build_rag_graph(
    collection=collection,
    embedding_model=embedding_model,
    llm=llm
)

print("API components initialized!")


# --------------------------------------------------
# 4. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Engineering Knowledge Assistant API is running"
    }


# --------------------------------------------------
# 5. DOCUMENT UPLOAD
# --------------------------------------------------

@app.post("/upload")
@limiter.limit("5/minute")
async def upload_document(
    request: Request,
    file: UploadFile = File(...)
):

    allowed_extensions = {".pdf", ".txt", ".md"}

    original_filename = file.filename or ""

    safe_filename = Path(
        original_filename.replace("\\", "/")
    ).name

    extension = Path(safe_filename).suffix.lower()

    if safe_filename in {"", ".", ".."}:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, TXT, and Markdown files are supported."
        )

    file_path = UPLOAD_DIR / safe_filename

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="File size cannot exceed 10 MB."
            )

        with file_path.open("wb") as buffer:
            buffer.write(content)

        result = ingest_file(
            file_path=str(file_path),
            collection=collection,
            embedding_model=embedding_model
        )

        return {
            "filename": safe_filename,
            **result
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Document processing failed."
        )

    finally:
        await file.close()


# --------------------------------------------------
# 6. HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "vector_database": "connected",
        "llm": "configured"
    }


# --------------------------------------------------
# 7. ASK QUESTION WITH CONVERSATION MEMORY
# --------------------------------------------------

@app.post("/ask")
@limiter.limit("10/minute")
def ask_question(
    request: Request,
    payload: QuestionRequest
):

    try:
        session_id = payload.session_id
        question = payload.question

        # Retrieve previous conversation
        chat_history = format_chat_history(session_id)

        # Rewrite follow-up question
        rewritten = rewrite_query(
            {
                "question": question,
                "chat_history": chat_history
            },
            llm
        )

        # Run RAG workflow
        result = rag_app.invoke({
            "question": rewritten["question"],
            "documents": [],
            "answer": "",
            "sources": [],
            "is_relevant": False,
            "is_valid": False,
            "retry_count": 0,
            "source_filter": None
        })

        # Save conversation
        save_message(
            session_id,
            "user",
            question
        )

        save_message(
            session_id,
            "assistant",
            result["answer"]
        )

        return {
            "session_id": session_id,
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "valid": result["is_valid"],
            "retries": result["retry_count"]
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to process the question."
        )


# --------------------------------------------------
# 8. LIST DOCUMENTS
# --------------------------------------------------

@app.get("/documents")
def list_documents():

    records = collection.get(
        include=["metadatas"]
    )

    counts = Counter(
        item["source"]
        for item in (records.get("metadatas") or [])
        if item and item.get("source")
    )

    return {
        "count": len(counts),
        "documents": [
            {
                "filename": filename,
                "chunks": chunks
            }
            for filename, chunks in sorted(counts.items())
        ]
    }


# --------------------------------------------------
# 9. DELETE DOCUMENT
# --------------------------------------------------

@app.delete("/documents/{filename}")
def delete_document(filename: str):

    results = collection.get(
        where={"source": filename},
        include=["metadatas"]
    )

    ids = results.get("ids", [])

    if not ids:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    collection.delete(ids=ids)

    # Also remove uploaded file if it exists
    file_path = UPLOAD_DIR / Path(filename).name

    if file_path.exists():
        file_path.unlink()

    return {
        "message": "Document deleted successfully",
        "filename": filename,
        "chunks_deleted": len(ids)
    }
