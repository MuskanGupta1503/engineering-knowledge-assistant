
# Engineering Knowledge Assistant

An AI-powered engineering knowledge assistant that enables developers to query technical documentation and receive context-aware, source-grounded answers.

Built using **Python, FastAPI, Streamlit, LangChain, LangGraph, Gemini, Groq, and ChromaDB**.

[GitHub Repository](https://github.com/MuskanGupta1503/engineering-knowledge-assistant) · [Live API](https://engineering-knowledge-assistant.onrender.com) · [API Documentation](https://engineering-knowledge-assistant.onrender.com/docs)

## Application Screenshots

### Application Interface

![Answer and Retrieval Experience](screenshots/Screenshot%202026-11-27%208.20.26%20PM.png)

### Answer and Retrieval Experience

![Application Interface](screenshots/Screenshot%202026-11-27%208.20.16%20PM.png)

## Key Features

- **Document ingestion:** Upload PDF, TXT, and Markdown engineering documents.
- **Hybrid retrieval:** Combines dense vector search with BM25 keyword retrieval.
- **Context-grounded answers:** Generates answers using retrieved documentation.
- **Source citations:** Returns source filenames alongside generated answers.
- **Conversation memory:** Supports contextual follow-up questions and query rewriting.
- **Agentic RAG workflow:** Uses LangGraph for retrieval relevance grading and answer validation.
- **REST API:** FastAPI endpoints for document ingestion and question answering.
- **Interactive frontend:** Streamlit interface for uploading documents and querying knowledge.
- **Rate limiting:** Protects API endpoints against excessive requests.
- **Automated tests:** Pytest coverage for API behavior and rate limiting.

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Frontend]
    B --> C[FastAPI Backend]
    C --> D[Document Ingestion]
    D --> E[Parsing and Chunking]
    E --> F[Gemini Embeddings]
    F --> G[ChromaDB]

    C --> H[Question Answering]
    H --> I[Query Rewriting]
    I --> J[Hybrid Retrieval]
    J --> G
    J --> K[BM25 Retrieval]
    G --> L[Reciprocal Rank Fusion]
    K --> L
    L --> M[LangGraph Workflow]
    M --> N[Groq LLM]
    N --> O[Answer Validation]
    O --> P[Answer with Sources]
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| LLM | Groq |
| Embeddings | Google Gemini |
| Vector Database | ChromaDB |
| Retrieval | Dense Search, BM25, Reciprocal Rank Fusion |
| AI Frameworks | LangChain, LangGraph |
| Testing | Pytest |
| Deployment | Render |
| Version Control | Git, GitHub |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome endpoint |
| GET | `/health` | Health check |
| POST | `/upload` | Upload and ingest documents |
| POST | `/ask` | Ask questions about uploaded documents |

Interactive API documentation is available at:

[Swagger UI](https://engineering-knowledge-assistant.onrender.com/docs)

## Testing

Automated tests are implemented using Pytest.

Run the test suite:

```bash
pytest -q
```

Tests cover API functionality and rate-limiting behavior.

## Current Limitations

- Conversation memory is stored in application memory and resets when the backend restarts.
- ChromaDB currently uses local persistent storage.
- Authentication and production-grade multi-user access controls are not implemented.
- Answer quality depends on uploaded documentation and retrieval quality.

## Running Locally

Clone the repository:

```bash
git clone https://github.com/MuskanGupta1503/engineering-knowledge-assistant.git
cd engineering-knowledge-assistant
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the required environment variables:

```bash
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

Start the backend:

```bash
uvicorn backend.main:app --reload
```

Start the frontend in another terminal:

```bash
streamlit run frontend/app.py
```

## Project Structure

```text
engineering-knowledge-assistant/
│
├── backend/
│   ├── config.py
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── ingestion/
│   ├── chunker.py
│   ├── parser.py
│   └── pipeline.py
│
├── rag/
│   ├── graph.py
│   ├── memory.py
│   └── qa.py
│
├── tests/
│   ├── test_api.py
│   └── test_rate_limit.py
│
├── screenshots/
├── requirements.txt
├── sample_api.txt
├── sample_engineering.txt
└── README.md
```
