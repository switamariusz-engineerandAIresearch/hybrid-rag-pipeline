import json

from hybrid_rag.index import Index, build_index
from hybrid_rag.io_utils import load_documents, load_qrels, load_queries
from hybrid_rag.models import Document

from fakes import HashingEmbedder


def test_index_round_trip(tmp_path):
    documents = [Document("wal", "write ahead log recovery", title="WAL")]
    index = build_index(
        documents,
        HashingEmbedder(),
        embedding_model="hashing",
        chunk_size=200,
        chunk_overlap=20,
    )
    index.save(tmp_path)
    loaded = Index.load(tmp_path)
    assert loaded.chunks[0].doc_id == "wal"
    assert loaded.chunks[0].text.startswith("WAL")
    assert loaded.embedding_model == "hashing"
    assert loaded.bm25.scores("recovery")[0] > 0


def test_json_and_jsonl_loaders(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "title": "Alpha", "text": "first passage"}),
                json.dumps({"id": "b", "text": "second passage"}),
            ]
        ),
        encoding="utf-8",
    )
    documents = load_documents(corpus)
    assert [doc.doc_id for doc in documents] == ["a", "b"]
    assert documents[0].body().startswith("Alpha")

    directory = tmp_path / "docs"
    directory.mkdir()
    (directory / "notes.md").write_text("hello from markdown", encoding="utf-8")
    loaded = load_documents(directory)
    assert loaded[0].doc_id == "notes"
    assert "hello from markdown" in loaded[0].text

    queries = tmp_path / "queries.json"
    queries.write_text(json.dumps([{"id": "q1", "text": "where"}]), encoding="utf-8")
    qrels = tmp_path / "qrels.json"
    qrels.write_text(
        json.dumps([{"query_id": "q1", "doc_id": "a", "relevance": 2}]),
        encoding="utf-8",
    )
    assert load_queries(queries) == [("q1", "where")]
    assert load_qrels(qrels) == {"q1": {"a": 2}}
