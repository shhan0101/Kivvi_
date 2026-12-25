"""Check retrieval defaults without a database, GPU or external model."""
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
