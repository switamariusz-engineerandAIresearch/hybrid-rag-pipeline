from __future__ import annotations

import numpy as np

from hybrid_rag.config import Settings
from hybrid_rag.index import Index
from hybrid_rag.models import Hit
from hybrid_rag.retrieve import bm25_search, dense_search, hybrid_search

MODES = ("bm25", "dense", "hybrid", "hybrid-rerank")


def normalize_mode(mode: str) -> str:
    cleaned = mode.strip().lower().replace("_", "-").replace("+", "-")
    aliases = {"rerank": "hybrid-rerank", "hybrid-reranker": "hybrid-rerank"}
    cleaned = aliases.get(cleaned, cleaned)
    if cleaned not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {', '.join(MODES)}")
    return cleaned


class Pipeline:
    def __init__(self, index: Index, settings: Settings, embedder=None, reranker=None) -> None:
        self.index = index
        self.settings = settings
        self.embedder = embedder
        self.reranker = reranker

    def search(self, query: str, mode: str = "hybrid-rerank", top_k: int | None = None) -> list[Hit]:
        resolved = normalize_mode(mode)
        limit = self.settings.top_k if top_k is None else top_k
        if limit <= 0:
            raise ValueError("top_k must be positive")
        if resolved == "bm25":
            return bm25_search(self.index, query, limit)
        if resolved == "dense":
            return dense_search(self.index, self._embed_query(query), limit)
        if resolved == "hybrid":
            return hybrid_search(
                self.index,
                query,
                self._embed_query(query),
                limit,
                self.settings.rrf_k,
            )
        pool = max(limit, self.settings.rerank_candidates)
        candidates = hybrid_search(
            self.index,
            query,
            self._embed_query(query),
            pool,
            self.settings.rrf_k,
        )
        if self.reranker is None:
            raise RuntimeError("hybrid-rerank requires a reranker")
        return self.reranker.rerank(query, candidates, limit)

    def _embed_query(self, query: str) -> np.ndarray:
        if self.embedder is None:
            raise RuntimeError("this mode requires an embedding model")
        vectors = self.embedder.encode([query])
        return np.asarray(vectors, dtype=np.float64)[0]
