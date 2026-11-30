from __future__ import annotations

from dataclasses import replace

import numpy as np

from hybrid_rag.config import Settings
from hybrid_rag.models import Hit


class CrossEncoderReranker:
    """Local cross-encoder. No API key is required."""

    def __init__(self, model_name: str, device: str = "cpu", max_length: int = 256) -> None:
        from sentence_transformers import CrossEncoder

        from hybrid_rag.embeddings import _resolve_device

        self.model_name = model_name
        self.device = _resolve_device(device)
        self.model = CrossEncoder(model_name, max_length=max_length, device=self.device)

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if top_k <= 0 or not hits:
            return []
        pairs = [(query, hit.text) for hit in hits]
        raw = self.model.predict(pairs, show_progress_bar=False, batch_size=16)
        scores = np.asarray(raw, dtype=np.float64).reshape(-1)
        if scores.shape[0] != len(hits):
            raise RuntimeError("cross-encoder returned an unexpected number of scores")
        order = sorted(range(len(hits)), key=lambda index: (-float(scores[index]), index))
        return [
            replace(hits[index], score=float(scores[index]), rank=rank)
            for rank, index in enumerate(order[:top_k], start=1)
        ]


class CohereReranker:
    """Optional hosted reranker. Used only when RERANKER=cohere and a key is set."""

    def __init__(self, api_key: str, model_name: str) -> None:
        if not api_key:
            raise RuntimeError(
                "COHERE_API_KEY is empty. Unset RERANKER or set it to cross-encoder "
                "to stay offline."
            )
        try:
            import cohere
        except ImportError as exc:
            raise RuntimeError(
                "the cohere package is not installed. Install it with "
                "'pip install cohere' or keep RERANKER=cross-encoder."
            ) from exc
        self.model_name = model_name
        self.client = cohere.Client(api_key)

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if top_k <= 0 or not hits:
            return []
        response = self.client.rerank(
            model=self.model_name,
            query=query,
            documents=[hit.text for hit in hits],
            top_n=min(top_k, len(hits)),
        )
        ranked: list[Hit] = []
        for rank, item in enumerate(response.results, start=1):
            source = hits[int(item.index)]
            ranked.append(replace(source, score=float(item.relevance_score), rank=rank))
        return ranked


def build_reranker(settings: Settings):
    if settings.reranker == "cross-encoder":
        return CrossEncoderReranker(
            settings.cross_encoder_model,
            device=settings.device,
            max_length=settings.cross_encoder_max_length,
        )
    if settings.reranker == "cohere":
        return CohereReranker(settings.cohere_api_key, settings.cohere_model)
    raise ValueError("RERANKER must be 'cross-encoder' or 'cohere'")
