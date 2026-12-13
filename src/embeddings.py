"""Embedding models for semantic retrieval, with a disk cache."""

import os
import time
import numpy as np

EMBEDDING_MODELS = {
    "minilm": {"name": "sentence-transformers/all-MiniLM-L6-v2", "query_prefix": ""},
    "bge-small": {"name": "BAAI/bge-small-en-v1.5", "query_prefix": "Represent this sentence for searching relevant passages: "},
}


class Encoder:
    """Wraps a SentenceTransformer so that queries get the right prefix."""

    def __init__(self, key, device=None):
        from sentence_transformers import SentenceTransformer
        self.key = key
        self.cfg = EMBEDDING_MODELS[key]
        self.model = SentenceTransformer(self.cfg["name"], device=device)

    def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, is_query=None):
        texts = list(texts)
        if is_query is None:
            is_query = len(texts) == 1          # a single text passed by the retriever = the question
        if is_query and self.cfg["query_prefix"]:
            texts = [self.cfg["query_prefix"] + t for t in texts]
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=normalize_embeddings,
                                 show_progress_bar=show_progress_bar, convert_to_numpy=True)


def cached_embeddings(encoder, ids, texts, cache_dir):
    """Embed all chunks once and store them as .npy (+ the id list), so experiments do not repeat
    the slow part. Returns (vectors, seconds_spent)."""
    os.makedirs(cache_dir, exist_ok=True)
    vec_path = os.path.join(cache_dir, f"emb_{encoder.key}.npy")
    ids_path = os.path.join(cache_dir, f"emb_{encoder.key}_ids.txt")
    if os.path.exists(vec_path) and os.path.exists(ids_path):
        cached_ids = open(ids_path).read().split("\n")
        if cached_ids == list(ids):
            return np.load(vec_path), 0.0
    t0 = time.time()
    vectors = encoder.encode(texts, batch_size=32, is_query=False, show_progress_bar=False)
    seconds = time.time() - t0
    np.save(vec_path, vectors.astype(np.float32))
    open(ids_path, "w").write("\n".join(ids))
    with open(os.path.join(cache_dir, f"emb_{encoder.key}_seconds.txt"), "w") as f:
        f.write(f"{seconds:.1f}")
    return vectors, seconds
