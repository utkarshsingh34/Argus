import logging
import math
import re

from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util

from config import BM25_KEEP_RATIO, MAX_SOURCES_FINAL, SEMANTIC_DEDUP_THRESHOLD
from tools.extractor import ExtractedContent

logger = logging.getLogger(__name__)

# Load embedding model once at module level
_embed_model = SentenceTransformer("all-MiniLM-L6-v2")


class RankedSource(ExtractedContent):
    bm25_score: float
    final_rank: int


def _tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric characters."""
    return [tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if tok]


def rank_sources(sources: list[ExtractedContent], query: str) -> list[RankedSource]:
    """Rank sources via BM25 scoring then semantic deduplication.

    Returns up to MAX_SOURCES_FINAL RankedSource items sorted by BM25 score descending.
    """
    if not sources:
        return []

    # --- Stage 1: BM25 scoring ---
    corpus = [_tokenize(s.title + " " + s.content) for s in sources]
    query_tokens = _tokenize(query)

    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query_tokens)

    scored = list(zip(sources, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    keep_count = max(1, math.ceil(len(sources) * BM25_KEEP_RATIO))
    # Floor: keep at least 3 if input had 3 or more
    if len(sources) >= 3:
        keep_count = max(keep_count, 3)

    scored = scored[:keep_count]
    logger.info("BM25 stage: kept %d/%d sources", len(scored), len(sources))

    # --- Stage 2: Semantic deduplication ---
    texts = [s.title + " " + s.content for s, _ in scored]
    embeddings = _embed_model.encode(texts, convert_to_tensor=True)
    sim_matrix = util.cos_sim(embeddings, embeddings)

    # Collect all pairs above threshold, sorted by similarity descending
    pairs = []
    for i in range(len(scored)):
        for j in range(i + 1, len(scored)):
            sim = sim_matrix[i][j].item()
            if sim > SEMANTIC_DEDUP_THRESHOLD:
                pairs.append((sim, i, j))
    pairs.sort(key=lambda x: x[0], reverse=True)

    removed: set[int] = set()
    for _, i, j in pairs:
        if i in removed or j in removed:
            continue
        # Remove the one with the lower BM25 score
        if scored[i][1] >= scored[j][1]:
            removed.add(j)
        else:
            removed.add(i)

    kept = [(s, score) for idx, (s, score) in enumerate(scored) if idx not in removed]
    logger.info("Dedup stage: removed %d duplicates, %d sources remain", len(removed), len(kept))

    # Cap at MAX_SOURCES_FINAL and assign ranks
    kept = kept[:MAX_SOURCES_FINAL]

    results = []
    for rank, (source, bm25_score) in enumerate(kept, start=1):
        results.append(
            RankedSource(
                **source.model_dump(),
                bm25_score=bm25_score,
                final_rank=rank,
            )
        )

    return results
