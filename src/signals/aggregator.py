"""
SentinelFlow — Signal Aggregator.

Rolling window sentiment aggregation across time buckets.
Computes market sentiment index, momentum, and volatility signals.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import structlog

from src.processing.sentiment import SentimentLabel
from src.processing.worker import ProcessedArticle

logger = structlog.get_logger(__name__)


@dataclass
class AggregatedSignal:
    """Time-bucketed aggregated sentiment signal."""

    timestamp: str
    window_minutes: int
    article_count: int
    sentiment_index: float     # [-1.0, 1.0] weighted average
    bullish_ratio: float       # % of bullish articles
    bearish_ratio: float       # % of bearish articles
    neutral_ratio: float       # % of neutral articles
    momentum: float            # Change rate of sentiment index
    volatility: float          # Standard deviation of scores
    avg_confidence: float      # Average model confidence
    top_tickers: list[str] = field(default_factory=list)


class SignalAggregator:
    """
    Rolling window sentiment aggregation engine.

    Maintains sliding windows (1min, 5min, 15min) of processed articles
    and computes real-time market sentiment signals.
    """

    def __init__(self, windows: list[int] | None = None) -> None:
        self._windows = windows or [1, 5, 15]  # minutes
        self._articles: deque[tuple[float, ProcessedArticle]] = deque(maxlen=10000)
        self._signal_history: deque[AggregatedSignal] = deque(maxlen=1000)
        self._total_ingested: int = 0

    async def ingest(self, article: ProcessedArticle) -> None:
        """Add a processed article to the aggregation window."""
        now = time.time()
        self._articles.append((now, article))
        self._total_ingested += 1

    def compute_signals(self) -> list[AggregatedSignal]:
        """
        Compute aggregated signals for all configured time windows.

        Returns:
            List of AggregatedSignal, one per window.
        """
        now = time.time()
        signals: list[AggregatedSignal] = []

        for window_min in self._windows:
            cutoff = now - (window_min * 60)
            window_articles = [
                article for ts, article in self._articles if ts >= cutoff
            ]

            signal = self._aggregate(window_articles, window_min)
            signals.append(signal)

        if signals:
            self._signal_history.append(signals[0])  # Store 1min signals

        return signals

    def _aggregate(
        self,
        articles: list[ProcessedArticle],
        window_minutes: int,
    ) -> AggregatedSignal:
        """Aggregate sentiment across a set of articles."""
        now = datetime.now(timezone.utc).isoformat()

        if not articles:
            return AggregatedSignal(
                timestamp=now,
                window_minutes=window_minutes,
                article_count=0,
                sentiment_index=0.0,
                bullish_ratio=0.0,
                bearish_ratio=0.0,
                neutral_ratio=0.0,
                momentum=0.0,
                volatility=0.0,
                avg_confidence=0.0,
            )

        n = len(articles)
        scores = [a.sentiment.score for a in articles]
        confidences = [a.sentiment.confidence for a in articles]

        # Sentiment counts
        bullish = sum(1 for a in articles if a.sentiment.label == SentimentLabel.BULLISH)
        bearish = sum(1 for a in articles if a.sentiment.label == SentimentLabel.BEARISH)
        neutral = n - bullish - bearish

        # Weighted sentiment index (confidence-weighted average)
        total_weight = sum(confidences) or 1.0
        weighted_scores = [s * c for s, c in zip(scores, confidences)]
        sentiment_index = sum(weighted_scores) / total_weight

        # Volatility (std dev of scores)
        mean_score = sum(scores) / n
        variance = sum((s - mean_score) ** 2 for s in scores) / n
        volatility = variance ** 0.5

        # Momentum (change from previous signal)
        momentum = 0.0
        if self._signal_history:
            prev = self._signal_history[-1]
            momentum = sentiment_index - prev.sentiment_index

        # Top tickers
        ticker_counts: dict[str, int] = {}
        for a in articles:
            for ticker in a.tickers:
                ticker_counts[ticker] = ticker_counts.get(ticker, 0) + 1
        top_tickers = sorted(ticker_counts, key=ticker_counts.get, reverse=True)[:5]

        return AggregatedSignal(
            timestamp=now,
            window_minutes=window_minutes,
            article_count=n,
            sentiment_index=round(sentiment_index, 4),
            bullish_ratio=round(bullish / n, 4),
            bearish_ratio=round(bearish / n, 4),
            neutral_ratio=round(neutral / n, 4),
            momentum=round(momentum, 4),
            volatility=round(volatility, 4),
            avg_confidence=round(sum(confidences) / n, 4),
            top_tickers=top_tickers,
        )

    @property
    def latest_signals(self) -> list[AggregatedSignal]:
        """Get the most recent signals for all windows."""
        return self.compute_signals()

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "total_ingested": self._total_ingested,
            "buffer_size": len(self._articles),
            "signal_history_size": len(self._signal_history),
            "windows": self._windows,
        }
