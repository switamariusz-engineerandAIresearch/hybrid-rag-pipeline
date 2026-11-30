# Hybrid RAG Pipeline

Retrieve passages with BM25 and a local bi-encoder, fuse the rankings, then reorder the pool with a local cross-encoder. The default path downloads two small public models on first use and after that runs with no API key. Cohere Rerank is optional and stays off unless you set a key.

## Architecture

```
documents ─► chunker ─► BM25 index
                    └─► bi-encoder ─► normalized vectors

query ─► BM25 ranking ─┐
      └─► dense ranking ┴─► reciprocal rank fusion ─► top 20 ─► cross-encoder ─► top k
```

| Stage | What it does | Default |
|---|---|---|
| Chunking | Splits text on paragraph, line, and word breaks, with overlap | 800 characters, 120 overlap |
| BM25 | Okapi BM25 over word tokens. idf is `log(1 + (N - df + 0.5) / (df + 0.5))` so common terms stay non-negative | `k1 = 1.5`, `b = 0.75` |
| Dense | Cosine similarity with a bi-encoder. Vectors are L2-normalized, so the score is a dot product | `sentence-transformers/all-MiniLM-L6-v2` |
| Fusion | Reciprocal rank fusion. A chunk at rank `r` contributes `1 / (k + r)` from each list | `k = 60` |
| Rerank | The cross-encoder scores the query together with each candidate and replaces the fusion order | `cross-encoder/ms-marco-MiniLM-L-6-v2`, top 20 in, top k out |

The index is an in-memory store: one NumPy matrix plus the chunk text. That is the right shape for a collection that fits in RAM. BM25, cosine, RRF, and the cross-encoder emit different kinds of scores, so compare ranks and the metrics below rather than raw score values across modes.

## Run

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pip install -e .
cp .env.example .env
```

The CPU wheel of PyTorch is enough. `pip install -r requirements.txt` also works; it will pull whatever PyTorch build `sentence-transformers` selects.

```bash
python -m hybrid_rag ingest data/sample_docs --index indexes/sample
python -m hybrid_rag query "What does a fencing token stop a paused worker from doing?" \
  --index indexes/sample --mode hybrid-rerank

python -m hybrid_rag eval --save-index indexes/eval
python -m hybrid_rag query "How do Bloom filters cut down unnecessary disk reads during an LSM lookup?" \
  --index indexes/eval --mode hybrid-rerank
```

Search modes are `bm25`, `dense`, `hybrid`, and `hybrid-rerank`.

`ingest` accepts a directory of `.md` and `.txt` files or a JSON / JSONL corpus with `id`, `text`, and an optional `title`. `eval` reads `eval/corpus.json`, `eval/queries.json`, and `eval/qrels.json`.

Settings live in the environment. `.env.example` lists them. `RERANKER=cohere` plus `COHERE_API_KEY` switches the query command to Cohere Rerank (`pip install cohere`). The eval command always measures the local cross-encoder.

```bash
pytest -q
```

## Evaluation

The labeled set is 48 short passages on storage engines and distributed systems, 22 questions, and graded judgments (`2` answers the question, `1` is related background). Passages are original notes written for this repo. `eval` indexes each passage as a single chunk (`--chunk-size 2000`), so a judgment lines up with one retrieved item.

For each question the script runs BM25, dense search, hybrid fusion, and hybrid fusion followed by the cross-encoder. Relevance uses the ranked document ids:

- **nDCG@k** uses gain `2^relevance - 1` and discount `log2(rank + 1)`. Unjudged passages contribute 0.
- **Recall@k** is the fraction of passages with relevance above 0 that appear in the top k.
- **MRR** is the reciprocal rank of the first passage with relevance above 0.

Figures are macro-averages over the 22 questions. Latency is the end-to-end query time after the models are loaded: query embedding, retrieval, and reranking when that mode uses it. Index construction is excluded. One untimed warmup call runs per mode, then each question is timed three times and reduced with a median. Mean, p50, and p95 are then taken across questions. The reranker rescores the hybrid top 20 and returns the top 10 used for the metrics.

These numbers are the output of `python -m hybrid_rag eval` on 30 Nov 2026. The machine was an Intel Xeon, Python 3.12.3, PyTorch 2.15.0+cpu, sentence-transformers 5.7.0, four Torch threads, device `cpu`. The table rounds quality to four decimals and latency to one decimal; full precision is in [`eval/results/summary.csv`](eval/results/summary.csv) and [`eval/results/metrics.json`](eval/results/metrics.json).

| Retriever | nDCG@5 | nDCG@10 | Recall@5 | Recall@10 | MRR | mean ms | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.8303 | 0.8651 | 0.8106 | 0.9394 | 0.9242 | 0.1 | 0.1 | 0.1 |
| Dense | 0.8883 | 0.8883 | 0.9318 | 0.9318 | 0.9091 | 5.2 | 4.9 | 7.4 |
| Hybrid (RRF) | 0.8658 | 0.8779 | 0.9167 | 0.9773 | 0.8902 | 5.0 | 5.0 | 5.4 |
| Hybrid + rerank | 0.9030 | 0.9155 | 0.9773 | 1.0000 | 0.9318 | 125.3 | 124.9 | 135.8 |

### How to read the rerank gap

On this set the cross-encoder is the accuracy step, and it is also where the time goes.

Against hybrid fusion, reranking changes the averages by **+0.0372 nDCG@5**, **+0.0376 nDCG@10**, **+0.0606 Recall@5**, **+0.0227 Recall@10**, and **+0.0417 MRR**. nDCG@5 improved on 9 questions, stayed the same on 10, and fell on 3. Recall@10 after reranking is 1.0: every judged-relevant passage landed in the top 10. Hybrid Recall@10 was 0.9773, so the reranker promoted at least one relevant passage that fusion had left outside the top 10. It can only reorder the 20 candidates fusion already returned.

The cleanest single question is q20, "How can a sketch estimate the number of distinct values in a few kilobytes without storing the values?" Hybrid and dense both rank `count-min-sketch` first and `hyperloglog` second, for nDCG@5 of 0.6309. Count-Min estimates item frequency. HyperLogLog estimates cardinality. The cross-encoder swaps them and nDCG@5 becomes 1.0000.

Fusion itself is a recall tool here, not a free nDCG win. Dense nDCG@5 is 0.8883 and hybrid nDCG@5 is 0.8658 (difference −0.0225). Hybrid Recall@10 is higher than dense (0.9773 versus 0.9318). q01 shows why a strong dense hit can be pulled down: for "How does a storage engine redo committed updates and discard incomplete ones after a process crash?" dense returns `wal-recovery` first (nDCG@5 1.0000). BM25 prefers `request-log-replay`, which repeats the question's words and describes an HTTP replay job. Fusion follows that lexical neighbor (`request-log-replay`, then `wal-recovery`, nDCG@5 0.6590), and the cross-encoder leaves the same top document in place (nDCG@5 0.6399).

Reranking can also move a partial passage upward. On q02, "Why can crash recovery avoid replaying the log from the first record?", hybrid already has the grade-2 checkpoint passage second, behind the write-ahead log. The cross-encoder inserts the request-log near miss above the checkpoint and nDCG@5 falls from 0.7967 to 0.6885. A higher average coexists with individual regressions. The per-question rankings are stored under `modes.*.per_query` in the metrics file.

Latency lines up with the work. BM25 over 48 chunks is a fraction of a millisecond (mean 0.074 ms in the CSV, which rounds to 0.1 in the table). Dense and hybrid means are 5.2 ms and 5.0 ms because both embed the query; scoring every chunk is cheap at this size. Hybrid plus the cross-encoder averages 125.3 ms (p50 124.9, p95 135.8). Pay that when the top of the list matters. Skip it when a few milliseconds and the dense ranking are enough.

Re-running `python -m hybrid_rag eval` overwrites the JSON and CSV. Relevance for these two models is deterministic on CPU; the latency columns move with the machine.

## Layout

```
src/hybrid_rag/     chunking, BM25, dense search, RRF, rerankers, CLI
eval/               corpus, questions, graded judgments, measured results
data/sample_docs/   three markdown notes for ingest
tests/              unit tests, plus a harness check that reranking changes rank
```

## License

No license is granted beyond what the repository host provides. The two models keep the licenses of their Hugging Face repositories.
