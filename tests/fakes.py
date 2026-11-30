import hashlib

import numpy as np

from hybrid_rag.bm25 import tokenize


class HashingEmbedder:
    """Bag-of-tokens encoder for tests. No model download."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                digest = hashlib.sha1(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                vectors[row, bucket] += 1.0
        return vectors


class PreferDocReranker:
    def __init__(self, doc_id: str) -> None:
        self.doc_id = doc_id

    def rerank(self, query: str, hits, top_k: int):
        from dataclasses import replace

        ordered = sorted(
            hits,
            key=lambda hit: (hit.doc_id == self.doc_id, hit.score),
            reverse=True,
        )
        return [
            replace(hit, score=float(hit.doc_id == self.doc_id), rank=rank)
            for rank, hit in enumerate(ordered[:top_k], start=1)
        ]
