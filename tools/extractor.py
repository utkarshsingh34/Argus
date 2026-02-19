import logging
from datetime import datetime, timezone

import trafilatura
from bs4 import BeautifulSoup
from pydantic import BaseModel

from config import MAX_CONTENT_LENGTH

logger = logging.getLogger(__name__)


class ExtractedContent(BaseModel):
    url: str
    title: str
    content: str
    word_count: int
    extracted_at: str  # ISO timestamp


def _extract_with_beautifulsoup(html: str) -> str | None:
    """Fallback extraction using BeautifulSoup paragraph tags."""
    try:
        soup = BeautifulSoup(html, "html.parser")
        paragraphs = soup.find_all("p")
        if not paragraphs:
            return None
        text = "\n".join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))
        return text if text else None
    except Exception as e:
        logger.warning("BeautifulSoup fallback failed: %s", e)
        return None


def extract(url: str) -> ExtractedContent | None:
    """Extract content from a URL using trafilatura with BS4 fallback.

    Returns ExtractedContent or None on failure.
    Never raises an exception to the caller.
    """
    try:
        logger.info("Fetching URL: %s", url)
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            logger.warning("trafilatura.fetch_url returned None for: %s", url)
            return None

        # Try trafilatura extraction
        content = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )

        # Get title from metadata
        metadata = trafilatura.extract_metadata(downloaded)
        title = metadata.title if metadata and metadata.title else ""

        # Fallback to BeautifulSoup if trafilatura extraction fails
        if not content:
            logger.info("trafilatura.extract returned None, trying BeautifulSoup fallback for: %s", url)
            content = _extract_with_beautifulsoup(downloaded)

        if not content:
            logger.warning("Both trafilatura and BeautifulSoup failed for: %s", url)
            return None

        # Truncate to max length
        content = content[:MAX_CONTENT_LENGTH]

        return ExtractedContent(
            url=url,
            title=title,
            content=content,
            word_count=len(content.split()),
            extracted_at=datetime.now(timezone.utc).isoformat(),
        )

    except Exception as e:
        logger.error("Extraction failed for %s: %s", url, e)
        return None
