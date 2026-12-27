"""Central configuration. Ollama settings can be overridden with environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "gita_verses.csv"
INDEX_DIR = BASE_DIR / "index"
FAISS_INDEX_PATH = INDEX_DIR / "gita.faiss"
INDEX_META_PATH = INDEX_DIR / "index_meta.json"
ASSETS_DIR = BASE_DIR / "assets"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_TIMEOUT_SECONDS = 120

TOP_K = 3                  # verses shown per answer
CANDIDATE_POOL = 10        # candidates fetched before re-ranking
MIN_SEMANTIC_SCORE = 0.25  # cosine similarity floor (semantic mode)
MIN_KEYWORD_SCORE = 0.20   # overlap floor (keyword fallback mode)
CATEGORY_BOOST = 0.10      # bonus when a verse's themes match detected topics
MAX_HISTORY_TURNS = 4      # previous user/assistant exchanges sent to the LLM
