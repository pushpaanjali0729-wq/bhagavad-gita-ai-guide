"""Build, save, and load the FAISS index, with a fingerprint to detect stale indexes."""
import hashlib
import json

import faiss
import numpy as np

from config import EMBEDDING_MODEL_NAME, FAISS_INDEX_PATH, INDEX_DIR, INDEX_META_PATH


def make_fingerprint(texts):
    digest = hashlib.sha256()
    digest.update(EMBEDDING_MODEL_NAME.encode("utf-8"))
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_and_save(embeddings, fingerprint):
    embeddings = np.asarray(embeddings, dtype="float32")
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2-D array.")

    index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product on normalised vectors
    index.add(embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    INDEX_META_PATH.write_text(json.dumps({
        "count": int(embeddings.shape[0]),
        "dim": int(embeddings.shape[1]),
        "model": EMBEDDING_MODEL_NAME,
        "fingerprint": fingerprint,
    }, indent=2), encoding="utf-8")
    return index


def load_index(expected_count, fingerprint):
    """Return (index_or_None, human-readable status). Never raises."""
    if not FAISS_INDEX_PATH.exists() or not INDEX_META_PATH.exists():
        return None, "Semantic index not built yet. Run `python build_index.py`. Using keyword search."
    try:
        meta = json.loads(INDEX_META_PATH.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint:
            return None, ("Dataset or model changed since the index was built. "
                          "Re-run `python build_index.py`. Using keyword search.")
        index = faiss.read_index(str(FAISS_INDEX_PATH))
    except Exception as exc:
        return None, f"Could not load the index ({exc}). Using keyword search."
    if index.ntotal != expected_count:
        return None, "Index size does not match the dataset. Re-run `python build_index.py`."
    return index, "Semantic index loaded."
