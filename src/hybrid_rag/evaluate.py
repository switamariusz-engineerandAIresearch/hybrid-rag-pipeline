from __future__ import annotations

import platform
import statistics
import time
from pathlib import Path

from hybrid_rag.metrics import latency_summary, ndcg_at_k, recall_at_k, reciprocal_rank
from hybrid_rag.pipeline import MODES, Pipeline, normalize_mode

METRIC_NOTES = {
    "ndcg@k": "Graded nDCG. Gain is 2^relevance - 1 and the discount is log2(rank + 1). Unjudged documents have gain 0.",
    "recall@k": "Fraction of documents with relevance > 0 that appear in the top k unique documents.",
    "mrr": "Reciprocal rank of the first document with relevance > 0.",
    "latency_ms": "Each query is timed end to end, excluding index construction. Repeats are reduced with a median, then mean, p50, and p95 are taken across queries.",
}


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _unique_docs(hits) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for hit in hits:
        if hit.doc_id in seen:
            continue
        seen.add(hit.doc_id)
        ordered.append(hit.doc_id)
    return ordered


def run_evaluation(
    pipeline: Pipeline,
    queries: list[tuple[str, str]],
    qrels: dict[str, dict[str, int]],
    *,
    modes: tuple[str, ...] = MODES,
    top_k: int = 10,
    ks: tuple[int, ...] = (5, 10),
    repeats: int = 3,
    warmup: int = 1,
) -> dict:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if any(k <= 0 or k > top_k for k in ks):
        raise ValueError("each k must be positive and no larger than top_k")
    known_docs = {chunk.doc_id for chunk in pipeline.index.chunks}
    for query_id, _text in queries:
        grades = qrels.get(query_id)
        if not grades:
            raise ValueError(f"query {query_id} has no relevance judgments")
        missing = sorted(set(grades) - known_docs)
        if missing:
            raise ValueError(f"query {query_id} judges unknown documents: {', '.join(missing)}")
    extra = sorted(set(qrels) - {query_id for query_id, _text in queries})
    if extra:
        raise ValueError(f"qrels refer to unknown queries: {', '.join(extra)}")

    resolved_modes = tuple(normalize_mode(mode) for mode in modes)
    report_modes: dict[str, dict] = {}
    for mode in resolved_modes:
        for _ in range(max(0, warmup)):
            pipeline.search(queries[0][1], mode=mode, top_k=top_k)
        per_query = []
        latency_ms = []
        for query_id, text in queries:
            samples = []
            hits = None
            for _ in range(repeats):
                started = time.perf_counter()
                hits = pipeline.search(text, mode=mode, top_k=top_k)
                samples.append((time.perf_counter() - started) * 1000.0)
            assert hits is not None
            elapsed = float(statistics.median(samples))
            ranked = _unique_docs(hits)
            grades = qrels[query_id]
            relevant = {doc_id for doc_id, grade in grades.items() if grade > 0}
            row = {
                "query_id": query_id,
                "query": text,
                "latency_ms": elapsed,
                "ranked_doc_ids": ranked,
            }
            for k in ks:
                row[f"ndcg@{k}"] = ndcg_at_k(ranked, grades, k)
                row[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
            row["mrr"] = reciprocal_rank(ranked, relevant)
            per_query.append(row)
            latency_ms.append(elapsed)
        metric_names = [f"ndcg@{k}" for k in ks] + [f"recall@{k}" for k in ks] + ["mrr"]
        report_modes[mode] = {
            "metrics": {
                name: sum(row[name] for row in per_query) / len(per_query) for name in metric_names
            },
            "latency_ms": latency_summary(latency_ms),
            "per_query": per_query,
        }

    return {
        "modes": report_modes,
        "comparison": _comparison(report_modes),
        "top_k": top_k,
        "ks": list(ks),
        "repeats": repeats,
        "warmup_calls": warmup,
        "queries": len(queries),
        "metric_definitions": METRIC_NOTES,
    }


def _comparison(modes: dict) -> dict:
    comparison: dict = {}
    if "hybrid" in modes and "dense" in modes:
        comparison["hybrid_minus_dense"] = _metric_delta(modes["hybrid"], modes["dense"])
    if "hybrid-rerank" in modes and "hybrid" in modes:
        comparison["hybrid_rerank_minus_hybrid"] = _metric_delta(
            modes["hybrid-rerank"], modes["hybrid"]
        )
        comparison.update(_query_deltas(modes["hybrid"], modes["hybrid-rerank"]))
    return comparison


def _metric_delta(left: dict, right: dict) -> dict[str, float]:
    return {
        name: float(left["metrics"][name] - right["metrics"][name])
        for name in left["metrics"]
    }


def _query_deltas(baseline: dict, candidate: dict) -> dict:
    base_rows = {row["query_id"]: row for row in baseline["per_query"]}
    improved = unchanged = regressed = 0
    largest = None
    for row in candidate["per_query"]:
        before = base_rows[row["query_id"]]
        delta = float(row["ndcg@5"] - before["ndcg@5"])
        if delta > 1e-12:
            improved += 1
        elif delta < -1e-12:
            regressed += 1
        else:
            unchanged += 1
        if largest is None or delta > largest["ndcg@5_delta"]:
            largest = {
                "query_id": row["query_id"],
                "query": row["query"],
                "ndcg@5_delta": delta,
                "hybrid_ndcg@5": before["ndcg@5"],
                "hybrid_rerank_ndcg@5": row["ndcg@5"],
                "hybrid_top": before["ranked_doc_ids"][:5],
                "hybrid_rerank_top": row["ranked_doc_ids"][:5],
            }
    return {
        "ndcg@5_query_counts": {
            "improved": improved,
            "unchanged": unchanged,
            "regressed": regressed,
        },
        "largest_ndcg@5_gain": largest,
    }


def runtime_provenance() -> dict[str, str | int | None]:
    threads = None
    torch_version = None
    sentence_transformers_version = None
    try:
        import torch

        torch_version = torch.__version__
        threads = int(torch.get_num_threads())
    except Exception:
        pass
    try:
        import sentence_transformers

        sentence_transformers_version = sentence_transformers.__version__
    except Exception:
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_model(),
        "torch": torch_version,
        "torch_num_threads": threads,
        "sentence_transformers": sentence_transformers_version,
    }


def format_markdown_table(report: dict) -> str:
    header = (
        "| Retriever | nDCG@5 | nDCG@10 | Recall@5 | Recall@10 | MRR | mean ms | p50 ms | p95 ms |"
    )
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    labels = {
        "bm25": "BM25",
        "dense": "Dense",
        "hybrid": "Hybrid (RRF)",
        "hybrid-rerank": "Hybrid + rerank",
    }
    lines = [header, rule]
    for mode, label in labels.items():
        block = report["modes"].get(mode)
        if block is None:
            continue
        metrics = block["metrics"]
        latency = block["latency_ms"]
        lines.append(
            "| {label} | {ndcg5:.4f} | {ndcg10:.4f} | {recall5:.4f} | {recall10:.4f} | {mrr:.4f} | {mean:.1f} | {p50:.1f} | {p95:.1f} |".format(
                label=label,
                ndcg5=metrics["ndcg@5"],
                ndcg10=metrics["ndcg@10"],
                recall5=metrics["recall@5"],
                recall10=metrics["recall@10"],
                mrr=metrics["mrr"],
                mean=latency["mean"],
                p50=latency["p50"],
                p95=latency["p95"],
            )
        )
    return "\n".join(lines)


def write_csv(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "mode",
        "ndcg@5",
        "ndcg@10",
        "recall@5",
        "recall@10",
        "mrr",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
    ]
    rows = [",".join(header)]
    for mode, block in report["modes"].items():
        metrics = block["metrics"]
        latency = block["latency_ms"]
        values = [
            mode,
            f"{metrics['ndcg@5']:.10f}",
            f"{metrics['ndcg@10']:.10f}",
            f"{metrics['recall@5']:.10f}",
            f"{metrics['recall@10']:.10f}",
            f"{metrics['mrr']:.10f}",
            f"{latency['mean']:.6f}",
            f"{latency['p50']:.6f}",
            f"{latency['p95']:.6f}",
        ]
        rows.append(",".join(values))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
