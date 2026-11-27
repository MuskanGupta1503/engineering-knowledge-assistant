# AI-Powered Engineering Knowledge Assistant

An AI-powered assistant that helps engineers search and understand technical documentation using Retrieval-Augmented Generation (RAG).

## Features

- Upload PDF, TXT, and Markdown documents
- Document parsing and intelligent text chunking
- Semantic search using Hugging Face embeddings
- Vector storage with ChromaDB
- Hybrid retrieval using dense search and BM25
- Context-grounded answers using Groq LLMs
- Source citations
- Conversation memory and follow-up questions
- LangGraph workflow with relevance grading and answer validation
- FastAPI backend
- Streamlit frontend
- API rate limiting
- Automated tests

## Architecture

1. Upload engineering documentation.
2. Parse and split documents into chunks.
3. Generate embeddings using Hugging Face.
4. Store vectors and metadata in ChromaDB.
5. Retrieve relevant documents using hybrid search.
6. Use LangGraph to coordinate retrieval, grading, generation, and validation.
7. Generate answers using Groq.
8. Serve the application through FastAPI and Streamlit.

## Tech Stack

- Python
- FastAPI
- Streamlit
- LangChain
- LangGraph
- Groq
- Hugging Face Sentence Transformers
- ChromaDB
- BM25
- Pytest

## Project Structure

    engineering-knowledge-assistant/
    ├── backend/
    ├── frontend/
    ├── ingestion/
    ├── rag/
    ├── tests/
    ├── requirements.txt
    ├── README.md
    └── .gitignore

## Setup

Install dependencies:

    pip install -r requirements.txt

Set your Groq API key as an environment variable:

    export GROQ_API_KEY="your_api_key"

Run the FastAPI backend:

    uvicorn backend.main:app --host 0.0.0.0 --port 8008

Run the Streamlit frontend in another terminal:

    streamlit run frontend/app.py

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Health check |
| POST | /upload | Upload a document |
| GET | /documents | List uploaded documents |
| DELETE | /documents/{filename} | Delete a document |
| POST | /ask | Ask an engineering question |

Interactive API documentation is available at `/docs`.

## Testing

Run automated tests:

    pytest -q

## Current Limitations

- Conversation memory is stored in application memory and resets when the backend restarts.
- ChromaDB currently uses local persistent storage.
- Authentication and production-grade multi-user access controls are not implemented.
- Answer quality depends on uploaded documentation and retrieval quality.

## Future Improvements

- Cloud-based vector database persistence
- Persistent conversation storage
- User authentication
- Production deployment
- Improved retrieval and evaluation
