"""Unit tests for SignalAggregator."""

from __future__ import annotations

import pytest

from src.ingestion.base import RawArticle
from src.processing.sentiment import SentimentResult, SentimentLabel
from src.processing.worker import ProcessedArticle
from src.signals.aggregator import SignalAggregator


@pytest.mark.asyncio
async def test_signal_aggregation() -> None:
    aggregator = SignalAggregator(windows=[1])

    article = RawArticle(
        article_id="art-1",
        title="Bullish tech rally continues",
        source="test",
        published_at="2025-01-15T12:00:00Z",
    )

    processed = ProcessedArticle(
        article=article,
        cleaned_text="Bullish tech rally continues",
        tickers=["NVDA"],
        sentiment=SentimentResult(
            label=SentimentLabel.BULLISH,
            score=0.8,
            confidence=0.9,
            model="vader",
            probabilities={"bullish": 0.8, "neutral": 0.1, "bearish": 0.1},
        ),
        processing_time_ms=5.0,
    )

    await aggregator.ingest(processed)
    signals = aggregator.compute_signals()

    assert len(signals) == 1
    assert signals[0].article_count == 1
    assert signals[0].bullish_ratio == 1.0
    assert "NVDA" in signals[0].top_tickers
