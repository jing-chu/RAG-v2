from fastapi import FastAPI, Query
from pydantic import BaseModel
from src.service.qa_service import answer_query
from src.utils.models import LLMResponse

app = FastAPI()

class QueryRequest(BaseModel):
    question: str
    top_k: int | None = 8

@app.post("/query", response_model=LLMResponse)
async def query_rag(req: QueryRequest):
    """
    Example:
    curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
         -d '{"question": "What is the observer pattern?"}'
    """
    result = answer_query(req.question, top_k=req.top_k)
    return result

