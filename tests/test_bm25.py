import math

import pytest

from hybrid_rag.bm25 import BM25Index, tokenize


def test_tokenizer_keeps_alphanumerics():
    assert tokenize("Write-ahead logs, 2PC!") == ["write", "ahead", "logs", "2pc"]


def test_rare_term_outranks_a_document_that_lacks_it():
    index = BM25Index(
        [
            "the cat sat on the mat",
            "the dog barked at dawn",
            "cats and dogs share a yard",
        ]
    )
    scores = index.scores("cat")
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]


def test_repeated_term_scores_higher_than_a_single_use():
    index = BM25Index(["dog", "dog dog dog"])
    scores = index.scores("dog")
    assert scores[1] > scores[0]


def test_score_matches_the_okapi_formula():
    index = BM25Index(["cats cats"], k1=1.5, b=0.75)
    idf = math.log(1.0 + (1 - 1 + 0.5) / (1 + 0.5))
    freq = 2
    denom = freq + 1.5 * (1 - 0.75 + 0.75 * 1)
    expected = idf * (freq * (1.5 + 1.0)) / denom
    assert index.scores("cats") == [pytest.approx(expected)]
