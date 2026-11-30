from __future__ import annotations

import json
from pathlib import Path

from hybrid_rag.models import Document


def load_records(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        records = []
        for line_number, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc.msg}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            records.append(item)
        return records
    payload = json.loads(raw)
    if isinstance(payload, list):
        if not all(isinstance(item, dict) for item in payload):
            raise ValueError(f"{path} must be a list of objects")
        return payload
    if isinstance(payload, dict):
        for key in ("documents", "queries", "qrels", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                if not all(isinstance(item, dict) for item in value):
                    raise ValueError(f"{path} field {key} must be a list of objects")
                return value
    raise ValueError(f"{path} must be a JSON list, JSONL, or an object with a list field")


def load_documents(path: Path) -> list[Document]:
    if path.is_dir():
        return _load_directory(path)
    documents = []
    seen: set[str] = set()
    for row in load_records(path):
        doc_id = str(row.get("id") or row.get("doc_id") or "").strip()
        text = str(row.get("text") or "").strip()
        if not doc_id or not text:
            raise ValueError(f"document in {path} is missing id or text")
        if doc_id in seen:
            raise ValueError(f"duplicate document id {doc_id}")
        seen.add(doc_id)
        documents.append(
            Document(doc_id=doc_id, text=text, title=str(row.get("title") or ""))
        )
    if not documents:
        raise ValueError(f"no documents in {path}")
    return documents


def _load_directory(path: Path) -> list[Document]:
    files = sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in {".md", ".txt", ".markdown"}
    )
    if not files:
        raise ValueError(f"no .md or .txt files in {path}")
    documents = []
    seen: set[str] = set()
    for file_path in files:
        relative = file_path.relative_to(path).with_suffix("")
        doc_id = relative.as_posix().replace("/", "-")
        if doc_id in seen:
            raise ValueError(f"duplicate document id {doc_id}")
        seen.add(doc_id)
        documents.append(
            Document(doc_id=doc_id, title=relative.name.replace("-", " "), text=file_path.read_text(encoding="utf-8"))
        )
    return documents


def load_queries(path: Path) -> list[tuple[str, str]]:
    queries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in load_records(path):
        query_id = str(row.get("id") or row.get("query_id") or "").strip()
        text = str(row.get("text") or row.get("query") or "").strip()
        if not query_id or not text:
            raise ValueError(f"query in {path} is missing id or text")
        if query_id in seen:
            raise ValueError(f"duplicate query id {query_id}")
        seen.add(query_id)
        queries.append((query_id, text))
    if not queries:
        raise ValueError(f"no queries in {path}")
    return queries


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    grades: dict[str, dict[str, int]] = {}
    for row in load_records(path):
        query_id = str(row.get("query_id") or "").strip()
        doc_id = str(row.get("doc_id") or "").strip()
        if not query_id or not doc_id:
            raise ValueError(f"qrel in {path} is missing query_id or doc_id")
        relevance = int(row["relevance"])
        if relevance <= 0:
            raise ValueError(f"qrel relevance for {query_id}/{doc_id} must be positive")
        bucket = grades.setdefault(query_id, {})
        bucket[doc_id] = max(bucket.get(doc_id, 0), relevance)
    if not grades:
        raise ValueError(f"no qrels in {path}")
    return grades
