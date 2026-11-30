from __future__ import annotations

import numpy as np

from hybrid_rag.index import Index
from hybrid_rag.models import Hit


def fuse_rrf(rankings: list[list[str]], rrf_k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked id lists with reciprocal rank fusion.

    score(id) = sum over lists of 1 / (rrf_k + rank), with ranks starting at 1.
    Ties break by id so the order is stable.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _as_unit(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm == 0.0:
        return array
    return array / norm


def _order_by_score(scores: np.ndarray) -> list[int]:
    # mergesort is stable, so equal scores keep the earlier chunk.
    return [int(index) for index in np.argsort(-scores, kind="mergesort")]


def _hits(index: Index, order: list[int], scores: np.ndarray, top_k: int) -> list[Hit]:
    hits: list[Hit] = []
    for rank, index_pos in enumerate(order[:top_k], start=1):
        chunk = index.chunks[index_pos]
        hits.append(
            Hit(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=float(scores[index_pos]),
                rank=rank,
            )
        )
    return hits


def dense_search(index: Index, query_vector: np.ndarray, top_k: int) -> list[Hit]:
    if top_k <= 0 or not index.chunks:
        return []
    query = _as_unit(query_vector)
    scores = index.embeddings.astype(np.float64) @ query
    return _hits(index, _order_by_score(scores), scores, top_k)


def bm25_search(index: Index, query: str, top_k: int) -> list[Hit]:
    if top_k <= 0 or not index.chunks:
        return []
    scores = np.asarray(index.bm25.scores(query), dtype=np.float64)
    return _hits(index, _order_by_score(scores), scores, top_k)


def hybrid_search(
    index: Index,
    query: str,
    query_vector: np.ndarray,
    top_k: int,
    rrf_k: int,
) -> list[Hit]:
    if top_k <= 0 or not index.chunks:
        return []
    # Full rankings are cheap at this project's scale and keep fusion exact.
    dense_hits = dense_search(index, query_vector, len(index.chunks))
    lexical_hits = bm25_search(index, query, len(index.chunks))
    fused = fuse_rrf(
        [
            [hit.chunk_id for hit in dense_hits],
            [hit.chunk_id for hit in lexical_hits],
        ],
        rrf_k=rrf_k,
    )
    by_id = {chunk.chunk_id: chunk for chunk in index.chunks}
    hits: list[Hit] = []
    for rank, (chunk_id, score) in enumerate(fused[:top_k], start=1):
        chunk = by_id[chunk_id]
        hits.append(
            Hit(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=float(score),
                rank=rank,
            )
        )
    return hits
