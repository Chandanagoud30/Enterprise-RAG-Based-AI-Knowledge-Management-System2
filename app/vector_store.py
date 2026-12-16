
from pathlib import Path
import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import CHROMA_DIR, COLLECTION_NAME


class VectorStore:
    def __init__(self):
        Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=10000
        )
        self.texts = []
        self.metadata = []
        self.ids = []
        self._load_existing_documents()

    def _load_existing_documents(self):
        rows = self.collection.get(include=["documents", "metadatas"])

        self.texts = rows["documents"] or []
        self.metadata = rows["metadatas"] or []
        self.ids = rows["ids"] or []

        if self.texts:
            self.vectorizer.fit(self.texts)

    def add_document(self, filename: str, chunks: list[str]) -> int:
        if not chunks:
            return 0

        safe_name = filename.replace("/", "_").replace("\\", "_")

        self.collection.delete(where={"document": safe_name})
        self._load_existing_documents()

        new_ids = [f"{safe_name}:{i}" for i in range(len(chunks))]
        new_metadata = [
            {"document": safe_name, "chunk": i}
            for i in range(len(chunks))
        ]

        self.texts.extend(chunks)
        self.metadata.extend(new_metadata)
        self.ids.extend(new_ids)

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=10000
        )
        self.vectorizer.fit(self.texts)

        self.collection.add(
            ids=new_ids,
            documents=chunks,
            metadatas=new_metadata
        )

        return len(chunks)

    def search(self, question: str, top_k: int = 4) -> list[dict]:
        if not self.texts:
            return []

        matrix = self.vectorizer.transform(self.texts)
        query_vector = self.vectorizer.transform([question])

        scores = (matrix @ query_vector.T).toarray().flatten()
        ranked = scores.argsort()[::-1][:top_k]

        results = []

        for index in ranked:
            if scores[index] <= 0:
                continue

            results.append({
                "text": self.texts[index],
                "document": self.metadata[index]["document"],
                "chunk": int(self.metadata[index]["chunk"]),
                "distance": float(1 - scores[index])
            })

        return results

    def list_documents(self) -> list[str]:
        return sorted({
            item["document"] for item in self.metadata
        })
