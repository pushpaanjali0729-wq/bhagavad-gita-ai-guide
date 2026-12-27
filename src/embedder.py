"""Sentence-embedding wrapper. Imported lazily so keyword mode works without torch installed."""
from functools import lru_cache

import numpy as np

from config import EMBEDDING_MODEL_NAME


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot be loaded or used."""


@lru_cache(maxsize=1)
def get_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "sentence-transformers is not installed. Run: pip install -r requirements.txt"
        ) from exc
    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as exc:
        raise EmbeddingError(
            f"Could not load embedding model '{EMBEDDING_MODEL_NAME}': {exc}"
        ) from exc


def embed_texts(texts):
    """Return L2-normalised float32 vectors (so inner product == cosine similarity)."""
    model = get_model()
    vectors = model.encode(
        list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    return np.asarray(vectors, dtype="float32")
