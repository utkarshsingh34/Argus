import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tools.search import search, SearchResult


def test_live_search_returns_results():
    """A live search for 'Python programming language' returns at least 1 result
    with non-empty title and url."""
    results = search("Python programming language")
    assert len(results) >= 1
    assert all(isinstance(r, SearchResult) for r in results)
    assert results[0].title != ""
    assert results[0].url != ""


def test_nonsense_query_returns_empty_or_no_raise():
    """A search with a nonsense query returns an empty list without raising."""
    results = search("asjkdhf928374hfkajsdhf92834hfkasjdhf")
    assert isinstance(results, list)
    # Should not raise — result may be empty or contain irrelevant results
