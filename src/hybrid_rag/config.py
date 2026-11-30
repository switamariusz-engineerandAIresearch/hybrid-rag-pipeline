from __future__ import annotations

import os
from dataclasses import dataclass, replace


def _text(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return float(value.strip())


@dataclass(frozen=True)
class Settings:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker: str = "cross-encoder"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    cross_encoder_max_length: int = 256
    cohere_api_key: str = ""
    cohere_model: str = "rerank-english-v3.0"
    device: str = "cpu"
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    rerank_candidates: int = 20
    top_k: int = 5
    chunk_size: int = 800
    chunk_overlap: int = 120

    @classmethod
    def from_env(cls) -> Settings:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        settings = cls(
            embedding_model=_text("EMBEDDING_MODEL", cls.embedding_model),
            reranker=_text("RERANKER", cls.reranker).lower(),
            cross_encoder_model=_text("CROSS_ENCODER_MODEL", cls.cross_encoder_model),
            cross_encoder_max_length=_int(
                "CROSS_ENCODER_MAX_LENGTH", cls.cross_encoder_max_length
            ),
            cohere_api_key=_text("COHERE_API_KEY", ""),
            cohere_model=_text("COHERE_RERANK_MODEL", cls.cohere_model),
            device=_text("DEVICE", cls.device).lower(),
            bm25_k1=_float("BM25_K1", cls.bm25_k1),
            bm25_b=_float("BM25_B", cls.bm25_b),
            rrf_k=_int("RRF_K", cls.rrf_k),
            rerank_candidates=_int("RERANK_CANDIDATES", cls.rerank_candidates),
            top_k=_int("TOP_K", cls.top_k),
            chunk_size=_int("CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_int("CHUNK_OVERLAP", cls.chunk_overlap),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.reranker not in {"cross-encoder", "cohere"}:
            raise ValueError("RERANKER must be 'cross-encoder' or 'cohere'")
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be positive")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        if self.top_k <= 0:
            raise ValueError("TOP_K must be positive")
        if self.rerank_candidates <= 0:
            raise ValueError("RERANK_CANDIDATES must be positive")
        if self.rrf_k <= 0:
            raise ValueError("RRF_K must be positive")
        if self.bm25_k1 <= 0 or not 0 <= self.bm25_b <= 1:
            raise ValueError("BM25_K1 must be positive and BM25_B must be between 0 and 1")
        if self.cross_encoder_max_length <= 8:
            raise ValueError("CROSS_ENCODER_MAX_LENGTH is too small")

    def replace(self, **changes: object) -> Settings:
        updated = replace(self, **changes)
        updated.validate()
        return updated
