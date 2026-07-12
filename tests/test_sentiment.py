"""Unit tests for SentimentAnalyzer."""

from __future__ import annotations

import pytest

from src.processing.sentiment import SentimentAnalyzer, SentimentLabel


def test_vader_bullish(analyzer: SentimentAnalyzer) -> None:
    text = "Surging corporate earnings and strong economic growth boost stock market rallies to record highs."
    result = analyzer.analyze_sync(text)
    assert result.label == SentimentLabel.BULLISH
    assert result.score > 0.0
    assert result.model == "vader"


def test_vader_bearish(analyzer: SentimentAnalyzer) -> None:
    text = "Severe economic recession, high inflation, and plunging revenue cause market panic and massive losses."
    result = analyzer.analyze_sync(text)
    assert result.label == SentimentLabel.BEARISH
    assert result.score < 0.0


@pytest.mark.asyncio
async def test_async_analyze(analyzer: SentimentAnalyzer) -> None:
    text = "Federal Reserve holds interest rates steady amid balanced outlook."
    result = await analyzer.analyze(text)
    assert isinstance(result.score, float)
    assert result.label in SentimentLabel
    analyzer.shutdown()
