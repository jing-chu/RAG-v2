from src.rag.bm25_index import BM25Index
from src.rag.retriever import search 

class HybridRetriever:
    def __init__(self, bm25_index_path):
        self.bm25 = BM25Index(bm25_index_path)

    def query(self, text, top_k=5):
        bm25_results = self.bm25.query(text, top_k=top_k)
        embed_results = search(text, k=top_k)
        # print(embed_results)
        embed_hits = []
        for c in embed_results:
            score = 1 / (1 + c.distance)  # simple normalization: closer distance → higher score
            embed_hits.append({"source": c.meta.source, "chunk": c.meta.chunk, "score": score})
        combined = {}
        for path, score in bm25_results:
            combined[path] = combined.get(path, 0) + score
        for item in embed_hits:
            path, score = item["source"], item["score"]
            combined[path] = combined.get(path, 0) + score

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]