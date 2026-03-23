from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app: str


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    limit: int = Field(default=5, ge=1, le=10)


class CitationResponse(BaseModel):
    chunk_id: str
    source: str
    page_number: int
    chunk_index: int
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    retrieved_chunks: int
