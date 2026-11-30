import json
from pathlib import Path


def test_recorded_eval_is_a_measured_report():
    report = json.loads(
        (Path(__file__).resolve().parents[1] / "eval" / "results" / "metrics.json").read_text()
    )
    assert report["queries"] == 22
    assert report["corpus_documents"] == 48
    assert report["chunks"] == 48
    assert report["reranker"] == "cross-encoder"
    assert report["runtime"]["torch_num_threads"] == 4
    for mode in ("bm25", "dense", "hybrid", "hybrid-rerank"):
        block = report["modes"][mode]
        assert len(block["per_query"]) == report["queries"]
        assert block["latency_ms"]["mean"] > 0
        for name, value in block["metrics"].items():
            assert 0.0 <= value <= 1.0, name
    counts = report["comparison"]["ndcg@5_query_counts"]
    assert counts["improved"] + counts["unchanged"] + counts["regressed"] == report["queries"]
