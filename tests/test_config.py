import pytest

from hybrid_rag.config import Settings
from hybrid_rag.rerank import build_reranker


def test_settings_read_the_environment(monkeypatch):
    monkeypatch.setenv("RERANKER", "cross-encoder")
    monkeypatch.setenv("RERANK_CANDIDATES", "15")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    settings = Settings.from_env()
    assert settings.rerank_candidates == 15
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"


def test_cohere_reranker_requires_a_key():
    settings = Settings(reranker="cohere", cohere_api_key="")
    with pytest.raises(RuntimeError, match="COHERE_API_KEY"):
        build_reranker(settings)


def test_unknown_reranker_is_rejected():
    with pytest.raises(ValueError):
        Settings(reranker="hosted").validate()