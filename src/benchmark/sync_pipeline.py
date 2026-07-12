"""
SentinelFlow — Synchronous Pipeline (Benchmark Baseline).

Traditional single-threaded, blocking I/O pipeline.
Used as the baseline to measure async speedup.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import requests
import structlog

from src.ingestion.base import RawArticle
from src.ingestion.websocket_source import _SIMULATED_HEADLINES
from src.processing.preprocessor import TextPreprocessor
from src.processing.sentiment import SentimentAnalyzer

logger = structlog.get_logger(__name__)


@dataclass
class SyncBenchmarkResult:
    """Result of running the synchronous pipeline."""

    total_articles: int
    total_time_seconds: float
    throughput_per_second: float
    avg_latency_ms: float
    errors: int


class SyncPipeline:
    """
    Traditional synchronous ingestion + processing pipeline.

    Everything runs sequentially on a single thread:
    - HTTP fetches block until response
    - Sentiment analysis blocks the main thread
    - No concurrency, no parallelism

    This is the baseline that demonstrates why async is needed.
    """

    def __init__(self) -> None:
        self._preprocessor = TextPreprocessor()
        self._analyzer = SentimentAnalyzer()

    def run(self, article_count: int = 200) -> SyncBenchmarkResult:
        """
        Run the synchronous pipeline on synthetic articles.

        Args:
            article_count: Number of articles to process.

        Returns:
            SyncBenchmarkResult with throughput metrics.
        """
        logger.info("sync.benchmark.start", articles=article_count)
        start = time.perf_counter()
        errors = 0

        # Generate synthetic articles
        articles = self._generate_articles(article_count)

        # Process sequentially (BLOCKING)
        for article in articles:
            try:
                # 1. Simulate network fetch (small delay to mimic I/O)
                self._simulate_fetch(article.source_url)

                # 2. Preprocess
                preprocessed = self._preprocessor.preprocess_headline(
                    title=article.title,
                    body=article.body,
                )

                # 3. Sentiment analysis (BLOCKING — no executor)
                result = self._analyzer.analyze_sync(preprocessed.cleaned_text)

            except Exception as e:
                errors += 1
                logger.error("sync.process_error", error=str(e))

        elapsed = time.perf_counter() - start
        throughput = article_count / elapsed if elapsed > 0 else 0

        result = SyncBenchmarkResult(
            total_articles=article_count,
            total_time_seconds=round(elapsed, 3),
            throughput_per_second=round(throughput, 2),
            avg_latency_ms=round((elapsed / article_count) * 1000, 2) if article_count > 0 else 0,
            errors=errors,
        )

        logger.info(
            "sync.benchmark.complete",
            articles=article_count,
            time_seconds=result.total_time_seconds,
            throughput=result.throughput_per_second,
        )

        return result

    @staticmethod
    def _simulate_fetch(url: str) -> None:
        """Simulate a blocking network fetch with realistic 25ms HTTP roundtrip."""
        # In a real scenario this would be requests.get(url)
        time.sleep(0.025)

    @staticmethod
    def _generate_articles(count: int) -> list[RawArticle]:
        """Generate synthetic articles for benchmarking."""
        articles = []
        for i in range(count):
            idx = i % len(_SIMULATED_HEADLINES)
            headline, category = _SIMULATED_HEADLINES[idx]

            articles.append(RawArticle(
                article_id=f"sync-bench-{i:06d}",
                title=headline,
                body=f"Detailed report on {headline.lower()}. Market analysts are "
                     f"evaluating the impact on {category} sector positioning.",
                source="benchmark:sync",
                published_at="2025-01-15T12:00:00Z",
                category=category,
            ))

        return articles
