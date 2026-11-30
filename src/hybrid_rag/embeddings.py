from __future__ import annotations

import numpy as np


class SentenceTransformerEmbedder:
    """Local bi-encoder. The model is downloaded once and then runs offline."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = _resolve_device(device)
        self.model = SentenceTransformer(model_name, device=self.device)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            width = int(self.model.get_sentence_embedding_dimension())
            return np.zeros((0, width), dtype=np.float32)
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.asarray(vectors, dtype=np.float32)


def _resolve_device(requested: str) -> str:
    requested = requested.strip().lower()
    if requested in {"", "cpu"}:
        return "cpu"
    if requested == "cuda":
        import torch

        if torch.cuda.is_available():
            return "cuda"
        print("cuda was requested but is not available; using cpu")
        return "cpu"
    raise ValueError("DEVICE must be 'cpu' or 'cuda'")
