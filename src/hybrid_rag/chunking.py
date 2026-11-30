from __future__ import annotations

from hybrid_rag.models import Chunk


def chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[Chunk]:
    """Split text into windows, preferring paragraph, line, and word breaks."""
    if not doc_id:
        raise ValueError("doc_id is required")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    windows: list[str] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window = normalized[start:end]
            cut = max(
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind(" "),
            )
            if cut >= chunk_size // 2:
                end = start + cut + 1
        piece = normalized[start:end].strip()
        if piece:
            windows.append(piece)
        if end >= length:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return [
        Chunk(chunk_id=f"{doc_id}:{position}", doc_id=doc_id, text=piece, position=position)
        for position, piece in enumerate(windows)
    ]
