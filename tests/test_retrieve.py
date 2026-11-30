from hybrid_rag.config import Settings
from hybrid_rag.index import build_index
from hybrid_rag.models import Document
from hybrid_rag.pipeline import Pipeline
from hybrid_rag.retrieve import fuse_rrf

from fakes import HashingEmbedder, PreferDocReranker


def test_rrf_prefers_a_document_both_lists_rank_well():
    fused = fuse_rrf([["a", "b", "c"], ["b", "c", "a"]], rrf_k=60)
    assert [item_id for item_id, _score in fused] == ["b", "a", "c"]


def test_hybrid_search_finds_the_lexical_match():
    documents = [
        Document("cats", "the cat sat on the mat"),
        Document("dogs", "the dog barked at dawn"),
    ]
    index = build_index(
        documents,
        HashingEmbedder(),
        embedding_model="hashing",
        chunk_size=200,
        chunk_overlap=0,
    )
    pipeline = Pipeline(index, Settings(), embedder=HashingEmbedder())
    hits = pipeline.search("cat", mode="hybrid", top_k=2)
    assert hits[0].doc_id == "cats"
    assert [hit.rank for hit in hits] == [1, 2]


def test_reranker_can_promote_a_buried_document():
    documents = [
        Document("alpha", "alpha storage recovery commit record redo"),
        Document(
            "beta",
            "beta storage engine redo committed updates discard incomplete process crash",
        ),
        Document("gamma", "gamma gardening soil and rainfall"),
    ]
    settings = Settings(rerank_candidates=3, top_k=3, chunk_size=400, chunk_overlap=0)
    index = build_index(
        documents,
        HashingEmbedder(),
        embedding_model="hashing",
        chunk_size=400,
        chunk_overlap=0,
    )
    pipeline = Pipeline(
        index,
        settings,
        embedder=HashingEmbedder(),
        reranker=PreferDocReranker("alpha"),
    )
    hybrid = pipeline.search("storage engine redo committed", mode="hybrid", top_k=3)
    reranked = pipeline.search("storage engine redo committed", mode="hybrid-rerank", top_k=3)
    assert hybrid[0].doc_id != "alpha"
    assert reranked[0].doc_id == "alpha"
