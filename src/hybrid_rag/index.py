from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hybrid_rag.bm25 import BM25Index
from hybrid_rag.chunking import chunk_text
from hybrid_rag.models import Chunk, Document


def _normalize_rows(embeddings: np.ndarray) -> np.ndarray:
    array = np.asarray(embeddings, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("embeddings must be a 2-d array")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (array / norms).astype(np.float32)


@dataclass
class Index:
    chunks: list[Chunk]
    embeddings: np.ndarray
    bm25: BM25Index
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    document_count: int

    def __post_init__(self) -> None:
        if len(self.chunks) != int(self.embeddings.shape[0]):
            raise ValueError("embedding rows do not match the number of chunks")
        if self.bm25.n_docs != len(self.chunks):
            raise ValueError("BM25 rows do not match the number of chunks")

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        payload = {
            "format": 1,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "bm25_k1": self.bm25.k1,
            "bm25_b": self.bm25.b,
            "document_count": self.document_count,
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "text": chunk.text,
                    "position": chunk.position,
                }
                for chunk in self.chunks
            ],
        }
        (directory / "index.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> Index:
        manifest_path = directory / "index.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"no index at {directory}")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunks = [
            Chunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                text=row["text"],
                position=int(row["position"]),
            )
            for row in payload["chunks"]
        ]
        embeddings = np.load(directory / "embeddings.npy")
        bm25 = BM25Index(
            [chunk.text for chunk in chunks],
            k1=float(payload["bm25_k1"]),
            b=float(payload["bm25_b"]),
        )
        return cls(
            chunks=chunks,
            embeddings=_normalize_rows(embeddings),
            bm25=bm25,
            embedding_model=str(payload["embedding_model"]),
            chunk_size=int(payload["chunk_size"]),
            chunk_overlap=int(payload["chunk_overlap"]),
            document_count=int(payload["document_count"]),
        )


def build_index(
    documents: list[Document],
    encoder,
    *,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
) -> Index:
    if not documents:
        raise ValueError("no documents to index")
    seen: set[str] = set()
    chunks: list[Chunk] = []
    for document in documents:
        if document.doc_id in seen:
            raise ValueError(f"duplicate document id {document.doc_id}")
        seen.add(document.doc_id)
        chunks.extend(
            chunk_text(document.body(), document.doc_id, chunk_size, chunk_overlap)
        )
    if not chunks:
        raise ValueError("documents produced no chunks")
    embeddings = _normalize_rows(encoder.encode([chunk.text for chunk in chunks]))
    if embeddings.shape[0] != len(chunks):
        raise ValueError("encoder returned a row count that does not match the chunks")
    return Index(
        chunks=chunks,
        embeddings=embeddings,
        bm25=BM25Index([chunk.text for chunk in chunks], k1=bm25_k1, b=bm25_b),
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        document_count=len(documents),
    )
