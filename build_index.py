"""Build the FAISS semantic index. Run once after installing, and again whenever the dataset changes."""
import sys

from src.data_loader import DatasetError, load_verses
from src.embedder import EmbeddingError, embed_texts
from src.vector_store import build_and_save, make_fingerprint
from config import DATA_PATH


def main():
    try:
        df = load_verses(DATA_PATH)
    except DatasetError as exc:
        print(f"Dataset error: {exc}")
        return 1

    texts = df["search_text"].tolist()
    print(f"Loaded {len(df)} verses. Creating embeddings (first run downloads the model)...")
    try:
        embeddings = embed_texts(texts)
    except EmbeddingError as exc:
        print(f"Embedding error: {exc}")
        return 1

    build_and_save(embeddings, make_fingerprint(texts))
    print("Index built successfully in ./index/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
