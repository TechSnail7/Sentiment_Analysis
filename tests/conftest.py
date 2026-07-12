"""Pytest fixtures for SentinelFlow."""

from __future__ import annotations

import pytest

from src.ingestion.base import RawArticle
from src.processing.preprocessor import TextPreprocessor
from src.processing.sentiment import SentimentAnalyzer


@pytest.fixture
def sample_article() -> RawArticle:
    """Return a sample RawArticle for testing."""
    return RawArticle(
        article_id="test-001",
        title="Federal Reserve signals potential rate cut in Q3 amid cooling CPI data",
        body="Market analysts note that $AAPL and $MSFT rallied following the dovish comments.",
        source="test:mock",
        published_at="2025-01-15T14:30:00Z",
        category="macro",
    )


@pytest.fixture
def preprocessor() -> TextPreprocessor:
    """Return a TextPreprocessor instance."""
    return TextPreprocessor()


@pytest.fixture
def analyzer() -> SentimentAnalyzer:
    """Return a sync-compatible VADER SentimentAnalyzer."""
    return SentimentAnalyzer(model="vader")
