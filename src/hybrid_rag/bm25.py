"""Okapi BM25 with a non-negative idf.

idf(term) = log(1 + (N - df + 0.5) / (df + 0.5))

The added 1 inside the log matches the form used by Lucene so very common
terms cannot contribute a negative score.
"""

from __future__ import annotations

import math
import re

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be positive and b must be between 0 and 1")
        self.k1 = k1
        self.b = b
        self._tf: list[dict[str, int]] = []
        self.doc_len: list[int] = []
        df: dict[str, int] = {}
        for text in texts:
            counts: dict[str, int] = {}
            for token in tokenize(text):
                counts[token] = counts.get(token, 0) + 1
            self._tf.append(counts)
            length = sum(counts.values())
            self.doc_len.append(length)
            for token in counts:
                df[token] = df.get(token, 0) + 1
        self.n_docs = len(texts)
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.idf = {
            token: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in df.items()
        }

    def scores(self, query: str) -> list[float]:
        scores = [0.0] * self.n_docs
        if self.n_docs == 0 or self.avgdl == 0:
            return scores
        for token in tokenize(query):
            idf = self.idf.get(token)
            if idf is None:
                continue
            for index, counts in enumerate(self._tf):
                freq = counts.get(token, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (
                    1.0 - self.b + self.b * self.doc_len[index] / self.avgdl
                )
                scores[index] += idf * (freq * (self.k1 + 1.0)) / denom
        return scores
