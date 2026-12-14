from openai import OpenAI
from app.config import OPENAI_API_KEY, OPENAI_MODEL, TOP_K
from app.vector_store import VectorStore

SYSTEM_PROMPT = (
    "You are an enterprise knowledge assistant. Answer only using the supplied context. "
    "If the context does not contain the answer, say you could not find enough information "
    "in the uploaded documents. Do not invent policies, dates, figures, or procedures. "
    "Cite supporting sources inline as [Source 1], [Source 2], etc."
)

class RAGService:
    def __init__(self):
        self.store = VectorStore()
        self.client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

    def answer(self, question: str) -> dict:
        hits = self.store.search(question, TOP_K)
        if not hits:
            return {"answer": "No documents have been indexed yet. Upload documents first.", "sources": []}
        context = "\n\n".join(
            f"[Source {i}] Document: {hit['document']}, chunk: {hit['chunk']}\n{hit['text']}"
            for i, hit in enumerate(hits, start=1)
        )
        sources = [
            {"document": h["document"], "chunk": h["chunk"], "excerpt": h["text"][:350]}
            for h in hits
        ]
        if self.client:
            response = self.client.chat.completions.create(
                model=OPENAI_MODEL, temperature=0.1,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"}
                ]
            )
            answer = response.choices[0].message.content or "The model returned an empty answer."
        else:
            answer = "OpenAI is not configured. Relevant retrieved excerpts:\n\n" + "\n\n".join(
                f"[Source {i}] {h['text']}" for i, h in enumerate(hits, start=1)
            )
        return {"answer": answer, "sources": sources}
