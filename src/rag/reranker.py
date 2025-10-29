from sentence_transformers import CrossEncoder

class LocalReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, candidates, top_k=3):
        """candidates = [{'text': ..., 'source': ...}, ...]"""
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        for i, s in enumerate(scores):
            candidates[i]["rerank_score"] = float(s)
        ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]