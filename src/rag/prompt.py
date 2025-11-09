# formats the text context into a proper LLM prompt
def build_prompt(query, reranked:list) -> list:
    """reranked = [{"text": "...", "source": "data/corpus/llm_concepts.md", "chunk": 0}, ...]"""
    allowed = sorted({d["source"] for d in reranked})
    allowed_str = "\n".join(f"- {src}" for src in allowed)
    context_blocks = []
    for d in reranked:
            context_blocks.append(f"[SOURCE: {d['source']} | CHUNK: {d['chunk']}]\n{d['text'][:1500]}")
    ctx = "\n\n".join(context_blocks)

    system_msg = {
        "role": "system",
        "content": (
            "You are a retrieval-augmented assistant. "
            "Answer questions **only** using the provided context below. "
            "If the context does not contain enough information, "
            "reply exactly with this JSON:\n"
            "{\n"
            "  \"answer\": \"Insufficient information in corpus.\",\n"
            "  \"sources\": []\n"
            "}\n"
            "Allowed sources:\n"
            f"{allowed_str}\n\n"
            "Use only those file paths in your answer. "
            "Return only valid JSON — no text before or after."
        )
    }
    #CONTEXT: what background text to use
    user_msg = {
        "role": "user",
        "content": (
            f"Context:\n{ctx}\n\n"
            f"Question: {query}\n\n"
            "Respond in this JSON format:\n"
            "{\n  \"answer\": \"...\",\n  \"sources\": [ {\"source\": \"...\", \"chunk\": ...}, ... ]\n}"
        )
    }
    return [system_msg, user_msg]

