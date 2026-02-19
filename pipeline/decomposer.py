import logging
import re

import spacy

from config import COMPLEXITY_SCORE_MIN, COMPLEXITY_SCORE_MAX, MAX_SUB_QUERIES
from llm.client import LLMClient
from llm.schemas import DecomposedQuery

logger = logging.getLogger(__name__)

# Load spaCy model once at module level
_nlp = spacy.load("en_core_web_sm")

SPLIT_KEYWORDS = [
    "vs", "versus", "and", "or", "compare",
    "difference between", "contrast", ",",
]


def _count_keyword_occurrences(query: str) -> int:
    """Count total occurrences of split keywords in query (case-insensitive)."""
    query_lower = query.lower()
    count = 0
    for kw in SPLIT_KEYWORDS:
        if kw == ",":
            count += query_lower.count(",")
        else:
            # Match whole words for short keywords to avoid partial matches
            count += len(re.findall(r"\b" + re.escape(kw) + r"\b", query_lower))
    return count


def _compute_complexity_score(query: str) -> float:
    """Compute the complexity score for routing decisions."""
    word_count = len(query.split())
    if word_count == 0:
        return 0.0
    split_keyword_count = _count_keyword_occurrences(query)
    return (split_keyword_count / word_count) + (word_count / 20)


def _passes_coherence(sub_query: str) -> bool:
    """Check if a sub-query has at least one named entity or noun chunk."""
    doc = _nlp(sub_query.strip())
    if list(doc.ents):
        return True
    if list(doc.noun_chunks):
        return True
    return False


class BaseDecomposer:
    def decompose(self, query: str) -> list[str]:
        raise NotImplementedError


class RuleBasedDecomposer(BaseDecomposer):
    def decompose(self, query: str) -> list[str]:
        """Split on the first matching keyword found in SPLIT_KEYWORDS priority order."""
        query_lower = query.lower()
        for kw in SPLIT_KEYWORDS:
            if kw == ",":
                if "," in query:
                    parts = [p.strip() for p in query.split(",") if p.strip()]
                    if len(parts) >= 2:
                        return parts
            else:
                pattern = re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
                if pattern.search(query):
                    parts = [p.strip() for p in pattern.split(query) if p.strip()]
                    if len(parts) >= 2:
                        return parts
        # No keyword matched — return the original query as single item
        return [query]


class LLMDecomposer(BaseDecomposer):
    def __init__(self, llm_client: LLMClient):
        self._client = llm_client

    def decompose(self, query: str) -> list[str]:
        """Use the LLM to decompose the query into sub-queries."""
        prompt = (
            f"Decompose the following research query into 2-5 self-contained, "
            f"searchable sub-queries. Each sub-query should be independently "
            f"understandable and useful for a web search.\n\n"
            f"Query: {query}\n\n"
            f"Return a JSON object with 'sub_queries' (list of strings) and "
            f"'reasoning' (one sentence explaining your decomposition)."
        )
        result = self._client.complete(prompt, DecomposedQuery)
        sub_queries = result.sub_queries

        # Truncate to MAX_SUB_QUERIES, keeping the longest by token count
        if len(sub_queries) > MAX_SUB_QUERIES:
            sub_queries.sort(key=lambda q: len(q.split()), reverse=True)
            sub_queries = sub_queries[:MAX_SUB_QUERIES]

        return sub_queries


def decompose_query(query: str, llm_client: LLMClient = None) -> list[str]:
    """Decompose a query into sub-queries using rule-based or LLM approach.

    Routes based on complexity score. Rule-based results undergo spaCy coherence
    check; if any sub-query fails, falls back to LLM.
    """
    if not query or not query.strip():
        return [query] if query else []

    if llm_client is None:
        llm_client = LLMClient()

    complexity = _compute_complexity_score(query)
    logger.info("Query complexity score: %.3f for '%s'", complexity, query)

    if COMPLEXITY_SCORE_MIN <= complexity <= COMPLEXITY_SCORE_MAX:
        # Try rule-based decomposition
        logger.info("Routing to RuleBasedDecomposer")
        rule_decomposer = RuleBasedDecomposer()
        sub_queries = rule_decomposer.decompose(query)

        # Coherence check with spaCy
        all_coherent = all(_passes_coherence(sq) for sq in sub_queries)
        if all_coherent:
            logger.info("All %d sub-queries passed coherence check", len(sub_queries))
            return sub_queries
        else:
            logger.info("Coherence check failed, falling back to LLMDecomposer")

    # LLM path — either complexity outside range or coherence failed
    logger.info("Routing to LLMDecomposer")
    llm_decomposer = LLMDecomposer(llm_client)
    return llm_decomposer.decompose(query)
