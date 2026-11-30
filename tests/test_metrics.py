import math

import pytest

from hybrid_rag.metrics import dcg, latency_summary, ndcg_at_k, recall_at_k, reciprocal_rank


def test_dcg_uses_exponential_gain_and_log_discount():
    # ranks 1 and 2, gains 2 and 1
    expected = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert dcg([2, 1]) == pytest.approx(expected)


def test_ndcg_is_one_for_the_ideal_order_and_lower_when_swapped():
    grades = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], grades, k=5) == pytest.approx(1.0)
    swapped = ndcg_at_k(["b", "a"], grades, k=5)
    assert 0 < swapped < 1


def test_recall_and_mrr():
    relevant = {"b", "d"}
    assert recall_at_k(["a", "c", "b"], relevant, k=2) == 0
    assert recall_at_k(["a", "c", "b"], relevant, k=3) == pytest.approx(0.5)
    assert reciprocal_rank(["a", "b", "d"], relevant) == pytest.approx(0.5)
    assert reciprocal_rank(["a", "c"], relevant) == 0


def test_latency_percentiles():
    summary = latency_summary([10, 20, 30, 40, 100])
    assert summary["mean"] == pytest.approx(40)
    assert summary["p50"] == pytest.approx(30)
    assert summary["min"] == 10
    assert summary["max"] == 100
    assert summary["p95"] > summary["p50"]
