from src.rag.bm25_index import BM25Index
from src.rag.retriever import search 

class HybridRetriever:
    
    def __init__(self, bm25_index_path=None, db_dir=None):
        from src.config import DATA_DIR, CHROMA_DIR
        self.bm25_index_path = bm25_index_path or DATA_DIR
        self.db_dir = db_dir or CHROMA_DIR
        self.bm25 = BM25Index(bm25_index_path)
        self.db_dir = db_dir

    def query(self, text, top_k=5):
        bm25_results = self.bm25.query(text, top_k=top_k)
        embed_results = search(text, k=top_k, db_dir=self.db_dir)
        # print(embed_results) => [RetrievedChunk(text='...', meta=ChunkMetadata(...), distance=...), RetrievedChunk(...)]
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
    
# [('data/corpus/javascript_patterns.md', 3.2699926087901585), 
# ('data/corpus/csharp_interview.md', 1.2620038167021237), 
# ('data/corpus/rag_pipeline.md', 1.2007391729926713), 
# ('data/corpus/llm_concepts.md', 1.0918252351707327), 
# ('data/corpus/python_basics.md', 0.6375986819083923)]