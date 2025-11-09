from pydantic import BaseModel, Field
from typing import List

class ChunkMetadata(BaseModel):
    source: str 
    chunk: int | None = None

class RetrievedChunk(BaseModel):
    text: str
    meta: ChunkMetadata
    distance: float | None = None #Optional

class LLMResponse(BaseModel):
    answer: str
    sources: List[ChunkMetadata]