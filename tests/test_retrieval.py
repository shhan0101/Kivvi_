"""Check retrieval defaults without a database, GPU or external model."""
from threading import Barrier, get_ident

import pytest

import config
from regcheck.impact_retrieval import _articles
from src.search.search import Searcher


def test_weighted_ranks():
    search = Searcher.__new__(Searcher)
    rows = search.fuse([{"chunk_id": "a"}, {"chunk_id": "b"}],
                       [{"chunk_id": "b"}])
    assert rows[0]["chunk_id"] == "b"
    assert rows[0]["score"] == pytest.approx(0.9 / 62 + 0.1 / 61)
    assert rows[1]["score"] == pytest.approx(0.9 / 61)
    assert config.TOP_K == 15


def test_representatives():
    search = Searcher.__new__(Searcher)
    rows = [{"doc_id": "a", "article": "제1조 제1항"},
            {"doc_id": "a", "article": "제1조 제2항"},
            {"doc_id": "b", "article": "제1조"}]
    assert search.rerank_window(rows, mode="best") == [rows[0], rows[2]]


def test_impact_uses_distinct_articles():
    assert _articles(["A", "A", "B"], [0, 1, 2], [2], 0.9, 2) == ["B", "A"]


def test_hybrid_search_overlap_and_order(monkeypatch):
    search = Searcher.__new__(Searcher)
    origin = get_ident()
    barrier = Barrier(2, timeout=5)
    filters = {"a", "b"}

    def vector(text, docs):
        assert get_ident() != origin
        assert (text, docs) == ("질문", filters)
        barrier.wait()
        return ["벡터"]

    def keywords(text, docs):
        assert get_ident() == origin
        assert (text, docs) == ("질문", filters)
        barrier.wait()
        return ["키워드"]

    monkeypatch.setattr("src.search.search.FAST_PIPELINE", True)
    search.vector_hits, search.bm25_hits = vector, keywords
    assert search._hybrid_hits("질문", filters) == (["벡터"], ["키워드"])


def test_sequential_search_and_worker_failure(monkeypatch):
    search = Searcher.__new__(Searcher)
    calls = []
    search.vector_hits = lambda *args: calls.append("vector")
    search.bm25_hits = lambda *args: calls.append("keyword")
    monkeypatch.setattr("src.search.search.FAST_PIPELINE", False)
    search._hybrid_hits("질문", None)
    assert calls == ["vector", "keyword"]

    def fail(*args):
        raise ValueError("Embedding failed")

    monkeypatch.setattr("src.search.search.FAST_PIPELINE", True)
    search.vector_hits = fail
    with pytest.raises(ValueError, match="Embedding failed"):
        search._hybrid_hits("질문", None)
