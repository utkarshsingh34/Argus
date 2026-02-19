import asyncio
import logging
from typing import TypedDict

from langgraph.graph import StateGraph, END

from llm.client import LLMClient
from pipeline.decomposer import decompose_query
from pipeline.synthesizer import synthesize
from tools.extractor import ExtractedContent, extract
from tools.ranker import RankedSource, rank_sources
from tools.search import search

logger = logging.getLogger(__name__)


class PipelineState(TypedDict):
    original_query: str
    sub_queries: list[str]
    raw_results: list[dict]
    extracted_content: list[dict]
    ranked_sources: list[dict]
    report: dict | None
    error: str | None


def _decompose_node(state: PipelineState) -> dict:
    try:
        logger.info("=== DECOMPOSE: '%s' ===", state["original_query"])
        sub_queries = decompose_query(state["original_query"])
        logger.info("Decomposed into %d sub-queries: %s", len(sub_queries), sub_queries)
        return {"sub_queries": sub_queries}
    except Exception as e:
        logger.error("Decompose failed: %s", e)
        return {"error": f"Decomposition failed: {e}"}


def _search_node(state: PipelineState) -> dict:
    try:
        sub_queries = state["sub_queries"]
        logger.info("=== SEARCH: %d sub-queries ===", len(sub_queries))

        async def _run_searches():
            loop = asyncio.get_event_loop()
            tasks = [loop.run_in_executor(None, search, sq) for sq in sub_queries]
            return await asyncio.gather(*tasks)

        all_results = asyncio.run(_run_searches())

        # Deduplicate by URL
        seen_urls: set[str] = set()
        deduped: list[dict] = []
        for results in all_results:
            for r in results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    deduped.append(r.model_dump())

        logger.info("Search found %d unique URLs", len(deduped))
        return {"raw_results": deduped}
    except Exception as e:
        logger.error("Search failed: %s", e)
        return {"error": f"Search failed: {e}"}


def _extract_node(state: PipelineState) -> dict:
    try:
        raw_results = state["raw_results"]
        urls = [r["url"] for r in raw_results]
        logger.info("=== EXTRACT: %d URLs ===", len(urls))

        async def _run_extractions():
            loop = asyncio.get_event_loop()
            tasks = [loop.run_in_executor(None, extract, url) for url in urls]
            return await asyncio.gather(*tasks)

        results = asyncio.run(_run_extractions())

        extracted = [r.model_dump() for r in results if r is not None]
        logger.info("Extracted content from %d/%d URLs", len(extracted), len(urls))
        return {"extracted_content": extracted}
    except Exception as e:
        logger.error("Extract failed: %s", e)
        return {"error": f"Extraction failed: {e}"}


def _rank_node(state: PipelineState) -> dict:
    try:
        extracted_dicts = state["extracted_content"]
        logger.info("=== RANK: %d sources ===", len(extracted_dicts))

        sources = [ExtractedContent(**d) for d in extracted_dicts]
        ranked = rank_sources(sources, state["original_query"])

        logger.info("Ranked down to %d sources", len(ranked))
        return {"ranked_sources": [r.model_dump() for r in ranked]}
    except Exception as e:
        logger.error("Rank failed: %s", e)
        return {"error": f"Ranking failed: {e}"}


def _synthesize_node(state: PipelineState) -> dict:
    try:
        ranked_dicts = state["ranked_sources"]
        logger.info("=== SYNTHESIZE: %d sources ===", len(ranked_dicts))

        ranked = [RankedSource(**d) for d in ranked_dicts]
        report = synthesize(state["original_query"], ranked)

        logger.info("Report generated: '%s'", report.title)
        return {"report": report.model_dump()}
    except Exception as e:
        logger.error("Synthesize failed: %s", e)
        return {"error": f"Synthesis failed: {e}"}


def _done_node(state: PipelineState) -> dict:
    logger.info("=== DONE ===")
    return {}


def _error_node(state: PipelineState) -> dict:
    error_msg = state.get("error", "Unknown error")
    logger.error("=== ERROR NODE: %s ===", error_msg)
    return {
        "report": {
            "title": "Error Report",
            "summary": f"Pipeline failed: {error_msg}",
            "sections": [],
            "sources": [],
            "confidence": 0.0,
        }
    }


def _check_error(state: PipelineState) -> str:
    if state.get("error"):
        return "error_node"
    return "continue"


def build_graph() -> StateGraph:
    """Build and compile the LangGraph pipeline."""
    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("decompose", _decompose_node)
    graph.add_node("search", _search_node)
    graph.add_node("extract", _extract_node)
    graph.add_node("rank", _rank_node)
    graph.add_node("synthesize", _synthesize_node)
    graph.add_node("done", _done_node)
    graph.add_node("error_node", _error_node)

    # Set entry point
    graph.set_entry_point("decompose")

    # Conditional edges after each node: check for error
    graph.add_conditional_edges("decompose", _check_error, {"continue": "search", "error_node": "error_node"})
    graph.add_conditional_edges("search", _check_error, {"continue": "extract", "error_node": "error_node"})
    graph.add_conditional_edges("extract", _check_error, {"continue": "rank", "error_node": "error_node"})
    graph.add_conditional_edges("rank", _check_error, {"continue": "synthesize", "error_node": "error_node"})
    graph.add_conditional_edges("synthesize", _check_error, {"continue": "done", "error_node": "error_node"})

    graph.add_edge("done", END)
    graph.add_edge("error_node", END)

    return graph.compile()


def run_pipeline(query: str) -> PipelineState:
    """Run the full research pipeline for the given query."""
    app = build_graph()
    initial_state: PipelineState = {
        "original_query": query,
        "sub_queries": [],
        "raw_results": [],
        "extracted_content": [],
        "ranked_sources": [],
        "report": None,
        "error": None,
    }
    return app.invoke(initial_state)
