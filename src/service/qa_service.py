import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from src.rag.hybrid_retriever import HybridRetriever
from src.rag.reranker import LocalReranker
from src.rag.prompt import build_prompt
from src.llm.client import chat
from src.utils.models import LLMResponse
from src.utils.clean_json import clean_json_output
from pydantic import ValidationError
import json

def has_good_context(retrieved, threshold=2.0):
    # Add a “context check” before calling the model
    return any(score > threshold for _, score in retrieved)

def answer_query(query:str, top_k=5) -> dict:
    hybrid = HybridRetriever() # retrieve(hybrid)
    ranked = hybrid.query(query, top_k=top_k) # hybrid search
    print("ranked: ", ranked)

    if not ranked or not has_good_context(ranked):
        print("No relevant documents, skipping LLM.")
        return LLMResponse.model_validate ({"answer": "Insufficient information in corpus.", "sources": []})
    
    candidates = []
    for path, score in ranked:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        candidates.append({"text": text, "source": path, "chunk": 0})

    reranker = LocalReranker() # reranking model
    reranked = reranker.rerank(query, candidates, top_k=3)
    """reranked = [{'text': ..., 'source': ..., 'rerank_score': ...,} ...]"""
    for d in reranked:
        d.setdefault("chunk", 0)

    msgs = build_prompt(query, reranked) # prompt construction
    """msgs =[{'role': 'system', 'content': ...}, {'role': 'user','content': 'Context:\n[SOURCE: data/corpus/javascript_patterns.md | CHUNK: 0]\n# JavaScript Design...'}]"""
    
    ans = chat(msgs) # Phi-3 response
    print(f"RAW MODEL OUTPUT: {ans}")

    try:
        cleaned = clean_json_output(ans) 
        data = json.loads(cleaned)
        for s in data.get("sources", []):
            if isinstance(s.get("chunk"), str):
                try:
                    s["chunk"] = int(s["chunk"])
                except ValueError:
                    s["chunk"] = 0
        
        allowed = {d["source"] for d in reranked}
        data["sources"] = [s for s in data.get("sources", []) if s.get("source") in allowed]

        if not data["sources"]:
            data = {"answer": "Insufficient information in corpus.", "sources": []}

        response = LLMResponse.model_validate_json(cleaned) # validation
        return response
        # print(f"Answer:\n{response.answer}\n")
        # print("Sources:")
        # for i, src in enumerate(response.sources, 1):
        #     print(f"{i}) {src.source}#chunk-{src.chunk}")
    except ValidationError as e:
        print("Could not parse model response as LLMResponse:")
        print(e)

if __name__ == "__main__":
    #answer_query("What is the observer pattern?")
    answer_query("What is Julia?")
