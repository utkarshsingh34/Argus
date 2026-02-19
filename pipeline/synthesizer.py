import logging

from llm.client import LLMClient
from llm.schemas import ResearchReport
from tools.ranker import RankedSource

logger = logging.getLogger(__name__)


def synthesize(
    query: str,
    ranked_sources: list[RankedSource],
    llm_client: LLMClient = None,
) -> ResearchReport:
    """Synthesize a research report from ranked sources using an LLM.

    If ranked_sources is empty, returns a minimal report without calling the LLM.
    """
    if not ranked_sources:
        logger.info("No ranked sources provided, returning empty report")
        return ResearchReport(
            title=f"Research: {query}",
            summary=f"No sources were found for the query: '{query}'. Unable to generate a report.",
            sections=[],
            sources=[],
            confidence=0.0,
        )

    if llm_client is None:
        llm_client = LLMClient()

    # Build the source context for the prompt
    source_blocks = []
    for i, src in enumerate(ranked_sources):
        source_blocks.append(
            f"[Source {i}] Title: {src.title}\n"
            f"URL: {src.url}\n"
            f"Content:\n{src.content}\n"
        )
    sources_text = "\n---\n".join(source_blocks)

    prompt = (
        f"You are a research assistant. Based on the following sources, write a "
        f"comprehensive research report answering the query.\n\n"
        f"Query: {query}\n\n"
        f"Sources:\n{sources_text}\n\n"
        f"Instructions:\n"
        f"- Write a clear title for the report\n"
        f"- Write a 2-3 sentence executive summary\n"
        f"- Create multiple sections (at least 2), each 100-200 words\n"
        f"- Cite sources by their index number in source_indices\n"
        f"- List all sources used with their index, title, url, and a relevance_score (0-1)\n"
        f"- Set confidence between 0 and 1 reflecting how well the sources "
        f"actually answer the query. Use 0.0 if sources are irrelevant, "
        f"1.0 if they comprehensively cover the topic.\n\n"
        f"Return a JSON object matching the ResearchReport schema."
    )

    logger.info("Calling LLM for synthesis with %d sources", len(ranked_sources))
    return llm_client.complete(prompt, ResearchReport)
