# Enterprise RAG-Based AI Knowledge Management System

A portfolio-ready Retrieval-Augmented Generation (RAG) application for uploading company documents, searching their content semantically, and answering questions with source references.

## Features
- PDF, DOCX, and TXT ingestion
- Text chunking and embedding generation
- Persistent ChromaDB vector storage
- Semantic retrieval with source metadata
- Grounded answers through OpenAI (optional)
- FastAPI backend and Streamlit UI
- Basic API-key protection for ingestion and querying
- Pytest tests for core text-processing functions

## Architecture
User -> Streamlit UI -> FastAPI -> Extract -> Chunk -> Embeddings -> ChromaDB
Question -> Embed -> Retrieve relevant chunks -> LLM answer + source references

## Quick start
Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/YOUR-USERNAME/enterprise-rag-knowledge-management.git
cd enterprise-rag-knowledge-management
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env`. Add an OpenAI API key to enable generated answers. Without a key, the app returns retrieved excerpts and references.

Run backend:
```bash
uvicorn app.main:app --reload
```

Run UI in another terminal:
```bash
streamlit run ui/streamlit_app.py
```

Open the Streamlit URL printed in the terminal. API docs: http://localhost:8000/docs

## Configuration
See `.env.example` for model, chunking, ChromaDB, API key, and retrieval settings.

## API
- `GET /health` — health check
- `POST /documents/upload` — upload PDF, DOCX, or TXT files
- `POST /chat` — ask a question grounded in indexed documents
- `GET /documents` — list indexed document names

Protected endpoints require `X-API-Key: <API_KEY>`.

## Tests
```bash
pytest -q
```

## Production hardening
This is a single-tenant portfolio MVP. Before production use, add real user identity, tenant-aware document isolation, authorization checks on every retrieval, malware scanning, upload limits, rate limiting, audit logs, secret management, observability, backups, and retrieval/answer-quality evaluation. The shared API key is for local demonstration only.

## Suggested GitHub description
Enterprise RAG Knowledge Management System built with Python, FastAPI, Streamlit, Sentence Transformers, ChromaDB, and OpenAI. Upload internal documents, perform semantic search, and generate grounded answers with source references.
