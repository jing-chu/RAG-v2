from pathlib import Path
from dotenv import load_dotenv
import os

# Load .env file at project startup
load_dotenv()

# Root project dir
ROOT_DIR = Path(__file__).resolve().parent.parent

# Model and data settings
MODEL_NAME = os.getenv("MODEL_NAME", "phi3")
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data" / "corpus"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT_DIR / ".chroma"))

# Optional: reranker or embedding model names
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
EMBEDDING_MODEL=os.getenv("sentence-transformers/all-MiniLM-L6-v2")

# Optional: API keys (don’t print them!)
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

# Debug info
if __name__ == "__main__":
    print("MODEL_NAME:", MODEL_NAME)
    print("DATA_DIR:", DATA_DIR)
    print("CHROMA_DIR:", CHROMA_DIR)
