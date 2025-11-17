## Hybrid Retrieval & API with Phi-3

Retrieval-Augmented Generation (RAG) system built in Python using Phi-3 via Ollama, combining BM25 lexical search with embedding-based retrieval and reranking for high-quality, grounded answers.
The project extends RAG-v1 pipeline by adding hybrid search, reranking, and API serving.

## Project Structure

```text
RAG-v2/
├── .env                         # Configuration variables (model, paths)
├── src/
│   ├── config.py                # Central config loader
│   ├── rag/
│   │   ├── bm25_index.py        # BM25 search index
│   │   ├── hybrid_retriever.py  # Combines BM25 + embeddings
│   │   ├── reranker.py          # Cross-encoder reranker
│   │   └── retriever.py         # Embedding-based retriever (Chroma)
│   ├── service/
│   │   ├── qa_service.py        # Core RAG pipeline logic
│   │   └── api.py               # FastAPI endpoint (/query)
│   ├── llm/
│   │   └── client.py            # Ollama chat wrapper
│   └── utils                    
├── data/
│   └── corpus/                  # Markdown/text documents
├── .chroma/                     # Local ChromaDB storage
└── README.md
```

## Workflow
### Index Documents

python -m src.rag.indexer --index data/corpus

### Run QA Pipeline

python -m src.service.qa_service

### Example output

ranked: [
  ('data/corpus/llm_concepts.md', 3.84),
  ('data/corpus/rag_pipeline.md', 2.10)
]

Answer:
An embedding converts text into numerical vectors that capture meaning...

Sources:
1) data/corpus/llm_concepts.md#chunk-0

## Run FastAPI Server
### Start the local API

uvicorn src.service.api:app --reload

API will run at http://127.0.0.1:8000

### Example request
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the observer pattern?"}'
```

### Example response
```json
{
  "answer": "The Observer Pattern defines a one-to-many relationship between objects...",
  "sources": [
    {"source": "data/corpus/javascript_patterns.md", "chunk": 0}
  ]
}
```

### Example request
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is PHP?"}'
```

### Example response
```json
{
  "answer": "Insufficient information in corpus.",
  "sources": []
}
```