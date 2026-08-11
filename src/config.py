import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PERSIST_DIR = str(PROJECT_ROOT / "data" / "chroma_db")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

# Model used to generate answers. claude-opus-5 is the most capable; for
# cheap iteration while developing, set CHAT_MODEL=claude-haiku-4-5 in .env.
CHAT_MODEL = os.environ.get("CHAT_MODEL", "claude-opus-5")

# Free, local embedding model (no API key needed) — Anthropic has no
# embeddings endpoint, so a separate embedding model is required for RAG.
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "150"))

# How many chunks to retrieve per question.
RETRIEVER_K = int(os.environ.get("RETRIEVER_K", "4"))

COLLECTION_NAME = "document_qa"
