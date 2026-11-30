from hybrid_rag.config import Settings
from hybrid_rag.evaluate import format_markdown_table, run_evaluation
from hybrid_rag.index import build_index
from hybrid_rag.models import Document
from hybrid_rag.pipeline import Pipeline

from fakes import HashingEmbedder, PreferDocReranker


def _pipeline() -> Pipeline:
    documents = [
        Document("alpha", "alpha storage recovery commit record redo"),
        Document(
            "beta",
            "beta storage engine redo committed updates discard incomplete process crash job",
        ),
        Document("gamma", "gamma gardening soil and rainfall"),
    ]
    settings = Settings(rerank_candidates=3, rrf_k=60)
    index = build_index(
        documents,
        HashingEmbedder(),
        embedding_model="hashing",
        chunk_size=500,
        chunk_overlap=0,
    )
    return Pipeline(
        index,
        settings,
        embedder=HashingEmbedder(),
        reranker=PreferDocReranker("alpha"),
    )


def test_harness_records_a_real_rerank_lift():
    queries = [
        (
            "q1",
            "how does a storage engine redo committed updates and discard incomplete ones after a process crash",
        )
    ]
    qrels = {"q1": {"alpha": 2}}
    report = run_evaluation(
        _pipeline(),
        queries,
        qrels,
        top_k=10,
        ks=(5, 10),
        repeats=1,
        warmup=0,
    )
    hybrid = report["modes"]["hybrid"]["metrics"]
    reranked = report["modes"]["hybrid-rerank"]["metrics"]
    assert reranked["mrr"] > hybrid["mrr"]
    assert reranked["ndcg@5"] > hybrid["ndcg@5"]
    assert report["comparison"]["ndcg@5_query_counts"]["improved"] == 1
    assert report["modes"]["hybrid"]["latency_ms"]["mean"] > 0
    table = format_markdown_table(report)
    assert "Hybrid + rerank" in table
    assert "Hybrid (RRF)" in table


def test_dataset_judgments_are_consistent():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    corpus = {row["id"] for row in json.loads((root / "eval" / "corpus.json").read_text())}
    queries = {row["id"] for row in json.loads((root / "eval" / "queries.json").read_text())}
    qrels = json.loads((root / "eval" / "qrels.json").read_text())
    judged: dict[str, set[str]] = {}
    for row in qrels:
        assert row["doc_id"] in corpus
        assert row["query_id"] in queries
        assert row["relevance"] in {1, 2}
        judged.setdefault(row["query_id"], set()).add(row["relevance"])
    assert judged.keys() == queries
    for grades in judged.values():
        assert 2 in grades
