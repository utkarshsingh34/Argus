import sys
import os
import subprocess
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llm.schemas import ResearchReport, ReportSection, SourceCitation, DecomposedQuery
from pipeline.synthesizer import synthesize
from tools.ranker import RankedSource


def _mock_ranked_source(index: int) -> RankedSource:
    return RankedSource(
        url=f"https://example.com/article-{index}",
        title=f"Article {index}",
        content=f"Content about topic {index} with detailed information " * 20,
        word_count=100,
        extracted_at=datetime.now(timezone.utc).isoformat(),
        bm25_score=1.0 - index * 0.1,
        final_rank=index + 1,
    )


def _mock_report() -> ResearchReport:
    return ResearchReport(
        title="Test Report",
        summary="This is a test summary of the research findings.",
        sections=[
            ReportSection(heading="Section 1", content="Content for section 1", source_indices=[0]),
            ReportSection(heading="Section 2", content="Content for section 2", source_indices=[1]),
        ],
        sources=[
            SourceCitation(index=0, title="Source 0", url="https://example.com/0", relevance_score=0.9),
            SourceCitation(index=1, title="Source 1", url="https://example.com/1", relevance_score=0.8),
        ],
        confidence=0.75,
    )


# --- Synthesizer tests ---

def test_synthesizer_empty_sources():
    """Empty sources returns confidence=0 without calling LLM."""
    mock_llm = MagicMock()
    result = synthesize("any query", [], mock_llm)
    assert result.confidence == 0.0
    assert result.summary  # not empty
    mock_llm.complete.assert_not_called()


def test_synthesizer_calls_llm_with_sources():
    """Synthesizer calls LLM when given sources."""
    sources = [_mock_ranked_source(i) for i in range(3)]
    mock_llm = MagicMock()
    mock_llm.complete.return_value = _mock_report()
    result = synthesize("test query", sources, mock_llm)
    assert mock_llm.complete.called
    assert isinstance(result, ResearchReport)


# --- Full pipeline CLI test ---

def test_full_pipeline_cli():
    """Run the full pipeline in-process with mocked LLM, real search + extraction.

    Uses 'Python vs JavaScript for web development' which routes to rule-based
    decomposer (complexity in [0.3, 0.8]), so only the synthesizer LLM call
    needs mocking.
    """
    from pipeline.orchestrator import run_pipeline

    mock_llm = MagicMock()
    mock_report = ResearchReport(
        title="Python vs JavaScript for Web Development",
        summary="A comprehensive comparison of Python and JavaScript for web development.",
        sections=[
            ReportSection(
                heading="Python",
                content="Python is widely used for backend web development with frameworks like Django and Flask. " * 5,
                source_indices=[0, 1],
            ),
            ReportSection(
                heading="JavaScript",
                content="JavaScript dominates frontend development and also works for backend via Node.js. " * 5,
                source_indices=[2, 3],
            ),
        ],
        sources=[
            SourceCitation(index=0, title="Python Web", url="https://example.com/python", relevance_score=0.9),
            SourceCitation(index=1, title="Django Docs", url="https://example.com/django", relevance_score=0.85),
            SourceCitation(index=2, title="JS Guide", url="https://example.com/js", relevance_score=0.88),
            SourceCitation(index=3, title="Node.js", url="https://example.com/node", relevance_score=0.82),
        ],
        confidence=0.8,
    )
    mock_llm.complete.return_value = mock_report

    # Patch LLMClient construction in synthesizer so the real LLM is never called
    with patch("pipeline.synthesizer.LLMClient", return_value=mock_llm):
        state = run_pipeline("compare Python vs JavaScript for web development")

    assert state.get("error") is None, f"Pipeline error: {state.get('error')}"
    report = state.get("report")
    assert report is not None
    assert report["title"]
    assert len(report["sections"]) >= 2
    assert len(report["sources"]) >= 1
    assert report["confidence"] > 0.3


# --- Error propagation test ---

def test_error_propagation():
    """Patching search to raise propagates error through the pipeline."""
    from pipeline.orchestrator import run_pipeline

    mock_llm = MagicMock()
    mock_decomposed = DecomposedQuery(
        sub_queries=["test sub-query"],
        reasoning="simple test",
    )
    mock_llm.complete.return_value = mock_decomposed

    def _exploding_search(query, max_results=8):
        raise RuntimeError("Intentional search failure")

    # Patch both the LLMClient (for decomposer) and search
    with patch("pipeline.decomposer.LLMClient", return_value=mock_llm), \
         patch("pipeline.orchestrator.search", side_effect=_exploding_search):
        state = run_pipeline("test query for error")

    assert state.get("error") is not None
    assert "search" in state["error"].lower() or "Search" in state["error"]
    # Error node should produce a report with confidence 0
    report = state.get("report")
    assert report is not None
    assert report["confidence"] == 0.0
