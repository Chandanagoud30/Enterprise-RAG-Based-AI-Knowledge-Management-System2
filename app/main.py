from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from app.config import API_KEY, CHUNK_SIZE, CHUNK_OVERLAP
from app.document_loader import extract_text, chunk_text
from app.schemas import ChatRequest, ChatResponse
from app.rag import RAGService

app = FastAPI(title="Enterprise RAG Knowledge Management API", version="1.0.0")
service = RAGService()

def verify_key(x_api_key: str | None):
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

@app.get("/health")
def health():
    return {"status": "ok", "service": "enterprise-rag"}

@app.post("/documents/upload")
async def upload_documents(files: list[UploadFile] = File(...),
                           x_api_key: str | None = Header(default=None)):
    verify_key(x_api_key)
    results = []
    for file in files:
        try:
            content = await file.read()
            text = extract_text(file.filename or "uploaded.txt", content)
            chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
            count = service.store.add_document(file.filename or "uploaded.txt", chunks)
            results.append({"filename": file.filename, "chunks_indexed": count, "status": "success"})
        except ValueError as exc:
            results.append({"filename": file.filename, "status": "error", "message": str(exc)})
    return {"results": results}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, x_api_key: str | None = Header(default=None)):
    verify_key(x_api_key)
    try:
        return service.answer(request.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {type(exc).__name__}")

@app.get("/documents")
def list_documents(x_api_key: str | None = Header(default=None)):
    verify_key(x_api_key)
    return {"documents": service.store.list_documents()}


@app.get("/")
def home():
    return {
        "message": "Enterprise RAG-Based AI Knowledge Management System",
        "status": "running",
        "docs": "/docs"
    }
