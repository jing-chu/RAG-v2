import ollama
from typing import List, Dict

# sends messages to Phi-3 via Ollama
def chat(messages: List[Dict[str, str]], model: str = "phi3", options={"temperature": 0}) -> str:
    response = ollama.chat(model=model, messages=messages)
    return response["message"]["content"]

# ```json
# {
#   "answer": "The Observer pattern is a software design pattern where an object, known as the subject, maintains a list of its dependents, called observers, which are notified and updated automatically when the internal state changes.",
#   "sources": [
#     {"source": "data/corpus/javascript_patterns.md", "chunk": 0},
#     {"source": "data/corpus/llm_concepts.md", "chunk": 0}
#   ]
# }
# ```
