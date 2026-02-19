import sys
import os
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import MAX_SUB_QUERIES
from llm.schemas import DecomposedQuery
from pipeline.decomposer import decompose_query, _compute_complexity_score


def _make_mock_llm(sub_queries: list[str], reasoning: str = "mock reasoning"):
    """Create a mock LLMClient that returns a DecomposedQuery."""
    mock = MagicMock()
    mock.complete.return_value = DecomposedQuery(
        sub_queries=sub_queries,
        reasoning=reasoning,
    )
    return mock


def test_rule_based_vs_query():
    """'Python vs JavaScript vs Go for backend' splits rule-based into 3 parts."""
    # complexity: keywords=2 ("vs" x2), words=7 → 2/7 + 7/20 = 0.286 + 0.35 = 0.636
    # Falls in [0.3, 0.8] → rule-based path
    # spaCy should find noun chunks in "Python", "JavaScript", "Go for backend"
    # Provide a mock LLM just in case coherence fails, but expect rule-based to work
    mock_llm = _make_mock_llm(["Python backend", "JavaScript backend", "Go backend"])
    result = decompose_query("Python vs JavaScript vs Go for backend", llm_client=mock_llm)
    assert len(result) == 3
    assert all(len(q) > 5 for q in result)


def test_complexity_score_routes_to_llm_for_short_query():
    """A short query with no keywords gets a high complexity score → LLM path."""
    # "quantum computing" → keywords=0, words=2 → 0/2 + 2/20 = 0.1
    # Score 0.1 < 0.3 → LLM path
    mock_llm = _make_mock_llm(["quantum computing basics", "quantum computing applications"])
    result = decompose_query("quantum computing", llm_client=mock_llm)
    mock_llm.complete.assert_called_once()
    assert len(result) == 2


def test_coherence_failure_triggers_llm():
    """'compare and contrast' splits into incoherent fragments → falls back to LLM."""
    # complexity: keywords=2 ("and", "compare"), words=3 → 2/3 + 3/20 = 0.667 + 0.15 = 0.817
    # Score 0.817 > 0.8 → goes directly to LLM path
    # But let's also test a query that enters rule-based but fails coherence:
    # "good vs bad" → keywords=1, words=3 → 1/3 + 3/20 = 0.333 + 0.15 = 0.483 → rule-based
    # "good" and "bad" are adjectives with no noun chunks or entities → coherence fails → LLM
    mock_llm = _make_mock_llm(["advantages of something", "disadvantages of something"])
    result = decompose_query("good vs bad", llm_client=mock_llm)
    mock_llm.complete.assert_called_once()
    assert len(result) == 2


def test_max_sub_queries_truncated():
    """LLM returning 7 sub-queries gets truncated to MAX_SUB_QUERIES."""
    seven_queries = [f"sub query {i} with some extra words" for i in range(7)]
    mock_llm = _make_mock_llm(seven_queries)
    # Use a query that routes to LLM (low complexity)
    result = decompose_query("test", llm_client=mock_llm)
    assert len(result) <= MAX_SUB_QUERIES


def test_empty_query_handled():
    """Empty query should not raise, return at least one item or empty list."""
    mock_llm = _make_mock_llm(["fallback"])
    result = decompose_query("", llm_client=mock_llm)
    assert isinstance(result, list)
    # Empty string → returns [""] or []
    result2 = decompose_query("   ", llm_client=mock_llm)
    assert isinstance(result2, list)


def test_final_rank_is_sequential():
    """Complexity score calculation is correct for known inputs."""
    # "Python vs JavaScript" → keywords=1, words=3 → 1/3 + 3/20 = 0.483
    score = _compute_complexity_score("Python vs JavaScript")
    assert 0.4 < score < 0.6
