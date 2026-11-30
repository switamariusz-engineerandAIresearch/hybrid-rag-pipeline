from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from hybrid_rag import __version__
from hybrid_rag.config import Settings
from hybrid_rag.embeddings import SentenceTransformerEmbedder
from hybrid_rag.evaluate import format_markdown_table, run_evaluation, runtime_provenance, write_csv
from hybrid_rag.index import Index, build_index
from hybrid_rag.io_utils import load_documents, load_qrels, load_queries
from hybrid_rag.pipeline import Pipeline, normalize_mode
from hybrid_rag.rerank import build_reranker


def configure_runtime() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        import torch

        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    except Exception:
        return


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag",
        description="Chunk documents, retrieve with BM25 and dense search, then rerank locally.",
    )
    parser.add_argument("--version", action="version", version=f"hybrid-rag {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="chunk and index a directory or a JSON/JSONL corpus")
    ingest.add_argument("source", type=Path, help="directory of .md/.txt files, or a JSON/JSONL corpus")
    ingest.add_argument("--index", type=Path, default=Path("indexes/default"))
    ingest.add_argument("--chunk-size", type=int, default=None)
    ingest.add_argument("--chunk-overlap", type=int, default=None)

    query = subparsers.add_parser("query", help="search a saved index")
    query.add_argument("text")
    query.add_argument("--index", type=Path, default=Path("indexes/default"))
    query.add_argument("--mode", default="hybrid-rerank")
    query.add_argument("--top-k", type=int, default=None)

    evaluate = subparsers.add_parser("eval", help="measure quality and latency on the labeled set")
    evaluate.add_argument("--corpus", type=Path, default=Path("eval/corpus.json"))
    evaluate.add_argument("--queries", type=Path, default=Path("eval/queries.json"))
    evaluate.add_argument("--qrels", type=Path, default=Path("eval/qrels.json"))
    evaluate.add_argument("--output", type=Path, default=Path("eval/results/metrics.json"))
    evaluate.add_argument("--csv", type=Path, default=Path("eval/results/summary.csv"))
    evaluate.add_argument("--save-index", type=Path, default=None)
    evaluate.add_argument("--top-k", type=int, default=10)
    evaluate.add_argument("--repeats", type=int, default=3)
    evaluate.add_argument("--warmup", type=int, default=1)
    evaluate.add_argument(
        "--chunk-size",
        type=int,
        default=2000,
        help="kept large so each labeled passage is one chunk (default: 2000)",
    )
    evaluate.add_argument("--chunk-overlap", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            return _ingest(args)
        if args.command == "query":
            return _query(args)
        if args.command == "eval":
            return _eval(args)
    except (ValueError, RuntimeError, FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.error(f"unknown command {args.command}")
    return 2


def _settings_for_chunks(chunk_size: int | None, chunk_overlap: int | None) -> Settings:
    settings = Settings.from_env()
    changes = {}
    if chunk_size is not None:
        changes["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        changes["chunk_overlap"] = chunk_overlap
    if changes:
        settings = settings.replace(**changes)
    return settings


def _ingest(args: argparse.Namespace) -> int:
    settings = _settings_for_chunks(args.chunk_size, args.chunk_overlap)
    configure_runtime()
    documents = load_documents(args.source)
    print(f"loading embedding model {settings.embedding_model}", flush=True)
    embedder = SentenceTransformerEmbedder(settings.embedding_model, device=settings.device)
    index = build_index(
        documents,
        embedder,
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        bm25_k1=settings.bm25_k1,
        bm25_b=settings.bm25_b,
    )
    index.save(args.index)
    print(
        f"indexed {index.document_count} documents as {len(index.chunks)} chunks into {args.index}"
    )
    return 0


def _query(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    mode = normalize_mode(args.mode)
    configure_runtime()
    index = Index.load(args.index)
    if mode != "bm25" and index.embedding_model != settings.embedding_model:
        raise ValueError(
            f"index was built with {index.embedding_model}, "
            f"but EMBEDDING_MODEL is {settings.embedding_model}"
        )
    embedder = None
    reranker = None
    if mode != "bm25":
        print(f"loading embedding model {settings.embedding_model}", flush=True)
        embedder = SentenceTransformerEmbedder(settings.embedding_model, device=settings.device)
    if mode == "hybrid-rerank":
        print(f"loading reranker ({settings.reranker})", flush=True)
        reranker = build_reranker(settings)
    pipeline = Pipeline(index, settings, embedder=embedder, reranker=reranker)
    hits = pipeline.search(args.text, mode=mode, top_k=args.top_k)
    print(f"query: {args.text}")
    print(f"mode: {mode}")
    if not hits:
        print("no results")
        return 0
    for hit in hits:
        snippet = " ".join(hit.text.split())
        if len(snippet) > 280:
            snippet = snippet[:277] + "..."
        print(f"{hit.rank:>2}  {hit.score:8.4f}  {hit.doc_id}")
        print(f"    {snippet}")
    return 0


def _eval(args: argparse.Namespace) -> int:
    settings = _settings_for_chunks(args.chunk_size, args.chunk_overlap)
    if settings.reranker != "cross-encoder":
        raise ValueError(
            "eval always measures the local cross-encoder. Set RERANKER=cross-encoder."
        )
    configure_runtime()
    documents = load_documents(args.corpus)
    queries = load_queries(args.queries)
    qrels = load_qrels(args.qrels)
    print(f"loading embedding model {settings.embedding_model}", flush=True)
    embedder = SentenceTransformerEmbedder(settings.embedding_model, device=settings.device)
    print(f"loading cross-encoder {settings.cross_encoder_model}", flush=True)
    reranker = build_reranker(settings)
    index = build_index(
        documents,
        embedder,
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        bm25_k1=settings.bm25_k1,
        bm25_b=settings.bm25_b,
    )
    if len(index.chunks) != index.document_count:
        print(
            f"warning: {index.document_count} documents became {len(index.chunks)} chunks; "
            "document-level judgments assume one chunk per passage",
            file=sys.stderr,
        )
    if args.save_index is not None:
        index.save(args.save_index)
        print(f"saved index to {args.save_index}")
    pipeline = Pipeline(index, settings, embedder=embedder, reranker=reranker)
    print(
        f"evaluating {len(queries)} queries over {index.document_count} documents "
        f"({len(index.chunks)} chunks)",
        flush=True,
    )
    measured = run_evaluation(
        pipeline,
        queries,
        qrels,
        top_k=args.top_k,
        repeats=args.repeats,
        warmup=args.warmup,
    )
    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "corpus_documents": index.document_count,
        "chunks": len(index.chunks),
        "embedding_model": settings.embedding_model,
        "reranker": settings.reranker,
        "cross_encoder_model": settings.cross_encoder_model,
        "rrf_k": settings.rrf_k,
        "rerank_candidates": settings.rerank_candidates,
        "bm25_k1": settings.bm25_k1,
        "bm25_b": settings.bm25_b,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "device": embedder.device,
        "runtime": runtime_provenance(),
        **measured,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(report, args.csv)
    print(format_markdown_table(report))
    comparison = report.get("comparison", {})
    counts = comparison.get("ndcg@5_query_counts")
    if counts:
        print(
            "nDCG@5 vs hybrid: "
            f"{counts['improved']} improved, {counts['unchanged']} unchanged, "
            f"{counts['regressed']} regressed"
        )
    print(f"wrote {args.output}")
    print(f"wrote {args.csv}")
    return 0
