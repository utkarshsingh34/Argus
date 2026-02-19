import logging
import time

from ddgs import DDGS
from pydantic import BaseModel

from config import SEARCH_RETRY_MAX

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str


def search(query: str, max_results: int = 8) -> list[SearchResult]:
    """Search DuckDuckGo with exponential backoff retry.

    Returns a list of SearchResult or an empty list on failure.
    Never raises an exception to the caller.
    """
    delays = [2 ** i for i in range(1, SEARCH_RETRY_MAX + 1)]  # 2, 4, 8

    for attempt in range(1, SEARCH_RETRY_MAX + 1):
        try:
            logger.info("Search attempt %d/%d for query: %s", attempt, SEARCH_RETRY_MAX, query)
            ddgs = DDGS()
            raw_results = list(ddgs.text(query, max_results=max_results))

            results = [
                SearchResult(
                    title=r.get("title", ""),
                    url=r.get("href", ""),
                    snippet=r.get("body", ""),
                )
                for r in raw_results
            ]
            logger.info("Search returned %d results for query: %s", len(results), query)

            # Rate limit: sleep 1 second between searches
            time.sleep(1)
            return results

        except Exception as e:
            logger.warning(
                "Search attempt %d/%d failed for query '%s': %s",
                attempt, SEARCH_RETRY_MAX, query, e,
            )
            if attempt < SEARCH_RETRY_MAX:
                delay = delays[attempt - 1]
                logger.info("Retrying in %d seconds...", delay)
                time.sleep(delay)

    logger.error("All %d search attempts failed for query: %s", SEARCH_RETRY_MAX, query)
    return []
