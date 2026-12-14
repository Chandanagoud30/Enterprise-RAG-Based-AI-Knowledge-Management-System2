from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)

class Source(BaseModel):
    document: str
    chunk: int
    excerpt: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
