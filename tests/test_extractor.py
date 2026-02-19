import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tools.extractor import extract, ExtractedContent


def test_extract_wikipedia_python():
    """Extracting from Wikipedia returns ExtractedContent with content <= 3000 chars."""
    result = extract("https://en.wikipedia.org/wiki/Python_(programming_language)")
    assert result is not None
    assert isinstance(result, ExtractedContent)
    assert len(result.content) <= 3000
    assert result.word_count > 0
    assert result.url == "https://en.wikipedia.org/wiki/Python_(programming_language)"
    assert result.extracted_at != ""


def test_extract_invalid_url_returns_none():
    """Extracting from an invalid URL returns None without raising."""
    result = extract("https://this-domain-does-not-exist-xyz123.com/page")
    assert result is None
