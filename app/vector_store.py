from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from app.config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL

class VectorStore:
    def __init__(self):
        Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)

    def add_document(self, filename: str, chunks: list[str]) -> int:
        if not chunks:
            return 0
        safe_name = filename.replace("/", "_").replace("\\", "_")
        self.collection.delete(where={"document": safe_name})
        vectors = self.embedder.encode(chunks, normalize_embeddings=True).tolist()
        ids = [f"{safe_name}:{i}" for i in range(len(chunks))]
        metadata = [{"document": safe_name, "chunk": i} for i in range(len(chunks))]
        self.collection.add(ids=ids, documents=chunks, embeddings=vectors, metadatas=metadata)
        return len(chunks)

    def search(self, question: str, top_k: int = 4) -> list[dict]:
        count = self.collection.count()
        if count == 0:
            return []
        vector = self.embedder.encode([question], normalize_embeddings=True).tolist()
        result = self.collection.query(
            query_embeddings=vector, n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"]
        )
        return [
            {"text": doc, "document": meta["document"], "chunk": int(meta["chunk"]),
             "distance": float(distance)}
            for doc, meta, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def list_documents(self) -> list[str]:
        rows = self.collection.get(include=["metadatas"])
        return sorted({m["document"] for m in (rows["metadatas"] or [])})
