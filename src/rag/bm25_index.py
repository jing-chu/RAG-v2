from rank_bm25 import BM25Okapi
import json
from pathlib import Path

class BM25Index:
    def __init__(self, data_path="data/corpus"):
        self.docs = []
        self.paths = []
        for file in Path(data_path).glob("*.md"):
            text = Path(file).read_text(encoding="utf-8")
            self.docs.append(text)
            self.paths.append(str(file))            
        tokenized = [doc.split() for doc in self.docs]
        self.bm25 = BM25Okapi(tokenized)

    def query(self, text, top_k=5):
        tokenized_query = text.split()
        scores = self.bm25.get_scores(tokenized_query)
        ranked = sorted(zip(self.paths, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
    
# index = BM25Index("data/corpus")
# print(index.query("observer pattern"))
# [
#   ('data/corpus/javascript_patterns.md', 1.6711980366492154), 
#   ('data/corpus/python_basics.md', 0.0), 
#   ('data/corpus/rag_pipeline.md', 0.0), 
#   ('data/corpus/csharp_interview.md', 0.0), 
#   ('data/corpus/llm_concepts.md', 0.0)
# ]