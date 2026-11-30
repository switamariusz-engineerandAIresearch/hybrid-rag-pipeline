from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    title: str = ""

    def body(self) -> str:
        if self.title.strip():
            return f"{self.title.strip()}\n\n{self.text.strip()}"
        return self.text.strip()


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    position: int


@dataclass(frozen=True)
class Hit:
    doc_id: str
    chunk_id: str
    text: str
    score: float
    rank: int
