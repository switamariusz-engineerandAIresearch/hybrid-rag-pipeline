"""Retrieval metrics.

nDCG uses graded gain ``2**relevance - 1`` and a ``log2(rank + 1)`` discount.
Recall and MRR treat any relevance above zero as relevant. Documents that
were not judged contribute nothing.
"""

from __future__ import annotations

import math

import numpy as np


def dcg(gains: list[int]) -> float:
    total = 0.0
    for index, gain in enumerate(gains):
        if gain <= 0:
            continue
        rank = index + 1
        total += (2.0**gain - 1.0) / math.log2(rank + 1.0)
    return total


def ndcg_at_k(ranked_ids: list[str], grades: dict[str, int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    gains = [grades.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal = sorted((grade for grade in grades.values() if grade > 0), reverse=True)[:k]
    idcg = dcg(ideal)
    if idcg == 0.0:
        return 0.0
    return dcg(gains) / idcg


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_ids:
        return 0.0
    found = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant_ids)
    return found / len(relevant_ids)


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for index, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / index
    return 0.0


def latency_summary(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        raise ValueError("no latency samples")
    values = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50, method="linear")),
        "p95": float(np.percentile(values, 95, method="linear")),
        "min": float(values.min()),
        "max": float(values.max()),
    }
