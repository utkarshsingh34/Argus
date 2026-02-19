import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datetime import datetime, timezone

from tools.extractor import ExtractedContent
from tools.ranker import rank_sources, RankedSource


def _make_source(index: int, content: str | None = None) -> ExtractedContent:
    """Create a mock ExtractedContent with distinct content per index."""
    if content is None:
        topics = [
            "machine learning algorithms optimize gradient descent convergence",
            "neural network architectures for image classification tasks",
            "natural language processing with transformer attention models",
            "reinforcement learning agents in simulated environments",
            "data preprocessing pipelines for feature engineering workflows",
            "bayesian optimization methods for hyperparameter tuning",
            "convolutional filters detect edges and textures in images",
            "recurrent networks handle sequential time series data",
            "generative adversarial networks produce realistic images",
            "support vector machines classify high dimensional data points",
        ]
        content = (topics[index % len(topics)] + " ") * 20
    return ExtractedContent(
        url=f"https://example.com/article-{index}",
        title=f"Article {index}",
        content=content,
        word_count=len(content.split()),
        extracted_at=datetime.now(timezone.utc).isoformat(),
    )


def test_bm25_reduces_sources():
    """10 mock sources, BM25 filters down, result capped at 8."""
    sources = [_make_source(i) for i in range(10)]
    result = rank_sources(sources, query="machine learning optimization")
    assert len(result) <= 8
    assert all(isinstance(r, RankedSource) for r in result)


def test_dedup_removes_near_identical():
    """3 sources with near-identical content should deduplicate to 1."""
    repeated = "identical content about the same topic repeated many times " * 30
    sources = [_make_source(i, content=repeated) for i in range(3)]
    result = rank_sources(sources, query="test")
    assert len(result) == 1


def test_min_floor_respected():
    """4 sources where 60% = 2.4 -> ceil 3, and floor is 3, so at least 3 kept."""
    sources = [_make_source(i) for i in range(4)]
    result = rank_sources(sources, query="machine learning optimization")
    assert len(result) >= 3


def test_final_rank_is_sequential():
    """Final ranks should be 1, 2, 3, ... in order."""
    sources = [_make_source(i) for i in range(5)]
    result = rank_sources(sources, query="machine learning optimization")
    ranks = [r.final_rank for r in result]
    assert ranks == list(range(1, len(result) + 1))


def test_empty_input():
    """Empty source list should return empty result."""
    assert rank_sources([], "any query") == []
