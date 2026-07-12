"""
SentinelFlow — Worker Pool.

N async workers consuming from the ingestion queue, processing
articles through the preprocessing → sentiment → signal pipeline.
Supports graceful shutdown and per-worker metrics.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

import structlog

from src.ingestion.base import RawArticle
from src.processing.preprocessor import TextPreprocessor
from src.processing.sentiment import SentimentAnalyzer, SentimentResult

logger = structlog.get_logger(__name__)


@dataclass
class ProcessedArticle:
    """Fully processed article with sentiment analysis."""

    article: RawArticle
    cleaned_text: str
    tickers: list[str]
    sentiment: SentimentResult
    processing_time_ms: float


@dataclass
class WorkerMetrics:
    """Per-worker performance metrics."""

    worker_id: int
    processed_count: int = 0
    error_count: int = 0
    total_latency_ms: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        if self.processed_count == 0:
            return 0.0
        return round(self.total_latency_ms / self.processed_count, 2)


class WorkerPool:
    """
    Async worker pool consuming from the ingestion queue.

    Each worker independently:
    1. Dequeues a RawArticle from the bounded queue
    2. Preprocesses the text (HTML strip, normalize, ticker extract)
    3. Runs sentiment analysis (offloaded to ProcessPoolExecutor)
    4. Emits the ProcessedArticle via the callback

    Supports graceful shutdown: workers finish processing current
    items and drain the queue before stopping.
    """

    def __init__(
        self,
        queue: asyncio.Queue[RawArticle | None],
        worker_count: int = 8,
        on_processed: Callable[[ProcessedArticle], Awaitable[None]] | None = None,
    ) -> None:
        self._queue = queue
        self._worker_count = worker_count
        self._on_processed = on_processed
        self._shutdown = asyncio.Event()
        self._preprocessor = TextPreprocessor()
        self._analyzer = SentimentAnalyzer()
        self._workers: list[asyncio.Task[None]] = []
        self._metrics: list[WorkerMetrics] = [
            WorkerMetrics(worker_id=i) for i in range(worker_count)
        ]
        self._processed_articles: list[ProcessedArticle] = []

    async def start(self) -> None:
        """Start all worker tasks."""
        logger.info("workers.starting", count=self._worker_count)

        self._workers = [
            asyncio.create_task(
                self._worker_loop(i),
                name=f"worker-{i}",
            )
            for i in range(self._worker_count)
        ]

    async def stop(self) -> None:
        """Gracefully stop all workers."""
        self._shutdown.set()

        # Send poison pills to unblock workers waiting on queue
        for _ in range(self._worker_count):
            try:
                self._queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)

        self._analyzer.shutdown()

        logger.info(
            "workers.stopped",
            total_processed=self.total_processed,
            total_errors=self.total_errors,
        )

    async def _worker_loop(self, worker_id: int) -> None:
        """Main loop for a single worker."""
        metrics = self._metrics[worker_id]
        logger.debug("worker.started", worker_id=worker_id)

        while not self._shutdown.is_set() or not self._queue.empty():
            try:
                # Wait for an article with timeout
                try:
                    article = await asyncio.wait_for(
                        self._queue.get(),
                        timeout=2.0,
                    )
                except asyncio.TimeoutError:
                    continue

                # Poison pill — shutdown signal
                if article is None:
                    self._queue.task_done()
                    break

                # Process the article
                start = time.perf_counter()

                try:
                    processed = await self._process_article(article)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    processed.processing_time_ms = elapsed_ms

                    metrics.processed_count += 1
                    metrics.total_latency_ms += elapsed_ms

                    self._processed_articles.append(processed)

                    # Emit via callback
                    if self._on_processed:
                        await self._on_processed(processed)

                    logger.debug(
                        "worker.processed",
                        worker_id=worker_id,
                        article_id=article.article_id,
                        sentiment=processed.sentiment.label.value,
                        score=processed.sentiment.score,
                        latency_ms=round(elapsed_ms, 2),
                    )

                except Exception as e:
                    metrics.error_count += 1
                    logger.error(
                        "worker.process_error",
                        worker_id=worker_id,
                        article_id=article.article_id,
                        error=str(e),
                    )

                self._queue.task_done()

            except asyncio.CancelledError:
                break

        logger.debug("worker.stopped", worker_id=worker_id, metrics=metrics)

    async def _process_article(self, article: RawArticle) -> ProcessedArticle:
        """Full processing pipeline for a single article."""
        # 1. Preprocess
        preprocessed = self._preprocessor.preprocess_headline(
            title=article.title,
            body=article.body,
        )

        # 2. Sentiment analysis (async — offloaded to executor)
        sentiment = await self._analyzer.analyze(preprocessed.cleaned_text)

        return ProcessedArticle(
            article=article,
            cleaned_text=preprocessed.cleaned_text,
            tickers=preprocessed.tickers + article.tickers,
            sentiment=sentiment,
            processing_time_ms=0.0,  # Set by caller
        )

    @property
    def total_processed(self) -> int:
        return sum(m.processed_count for m in self._metrics)

    @property
    def total_errors(self) -> int:
        return sum(m.error_count for m in self._metrics)

    @property
    def avg_latency_ms(self) -> float:
        total_lat = sum(m.total_latency_ms for m in self._metrics)
        total_cnt = sum(m.processed_count for m in self._metrics)
        return round(total_lat / total_cnt, 2) if total_cnt > 0 else 0.0

    @property
    def processed_articles(self) -> list[ProcessedArticle]:
        return self._processed_articles

    @property
    def stats(self) -> dict[str, Any]:
        """Return worker pool statistics."""
        return {
            "worker_count": self._worker_count,
            "total_processed": self.total_processed,
            "total_errors": self.total_errors,
            "avg_latency_ms": self.avg_latency_ms,
            "queue_size": self._queue.qsize(),
            "workers": [
                {
                    "id": m.worker_id,
                    "processed": m.processed_count,
                    "errors": m.error_count,
                    "avg_latency_ms": m.avg_latency_ms,
                }
                for m in self._metrics
            ],
        }
