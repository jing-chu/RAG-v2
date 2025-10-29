import argparse
from src.rag.indexer import build_or_update_index
from src.rag.hybrid_retriever import HybridRetriever
from src.rag.reranker import LocalReranker


# Command-line arguments
# --index data/corpus: Build / update index from that folder
# --query "What is embedding?": Run a query through retriaval and Phi3 
parser = argparse.ArgumentParser()
parser.add_argument("--index", type=str)
parser.add_argument("--query", type=str)
parser.add_argument("--k", type=int, default=5)
args = parser.parse_args()

if args.index:
    build_or_update_index(args.index) # Indexed 104 chunks from 5 files.

if args.query:  
    hybrid = HybridRetriever()
    ranked_docs = hybrid.query(args.query, top_k=5)
    candidates = []
    for path, score in ranked_docs:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        candidates.append({"text": text, "source": path})

    reranker = LocalReranker()
    final_chunks = reranker.rerank(args.query, candidates, top_k=3)

    for c in final_chunks:
        print(f"{c['source']} — {c['rerank_score']:.2f}")

# data/corpus/javascript_patterns.md — -5.51
# data/corpus/llm_concepts.md — -10.18
# data/corpus/rag_pipeline.md — -10.28