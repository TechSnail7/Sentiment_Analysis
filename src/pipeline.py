"""
SentinelFlow — Pipeline Orchestrator.

Wires together ingestion → queue → workers → aggregator → store.
Manages graceful startup/shutdown with signal handlers.
"""

from __future__ import annotations

import asyncio
import signal
import time
from typing import Any

import structlog

from src.config import get_settings
from src.ingestion.base import RawArticle
from src.ingestion.fetcher import AsyncFetcherPool
from src.processing.worker import ProcessedArticle, WorkerPool
from src.signals.aggregator import SignalAggregator
from src.signals.store import SignalStore

logger = structlog.get_logger(__name__)


class SentinelPipeline:
    """
    Main pipeline orchestrator.

    Manages the full lifecycle:
    1. Initialize store
    2. Start fetcher pool (producers)
    3. Start worker pool (consumers)
    4. Run signal aggregation loop
    5. Handle graceful shutdown
    """

    def __init__(self) -> None:
        settings = get_settings()

        # Bounded queue — the backpressure mechanism
        self._queue: asyncio.Queue[RawArticle | None] = asyncio.Queue(
            maxsize=settings.queue_max_size
        )

        self._store = SignalStore()
        self._aggregator = SignalAggregator()
        self._fetcher = AsyncFetcherPool(queue=self._queue)
        self._workers = WorkerPool(
            queue=self._queue,
            worker_count=settings.worker_count,
            on_processed=self._on_article_processed,
        )

        self._shutdown = asyncio.Event()
        self._start_time: float = 0.0
        self._signal_interval = 10  # Aggregate signals every 10 seconds

    async def run(self) -> None:
        """
        Run the full pipeline until shutdown is signaled.

        Handles SIGINT/SIGTERM for graceful shutdown.
        """
        self._start_time = time.time()

        # Register signal handlers (Unix-only, skip on Windows)
        try:
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, self._handle_shutdown)
        except NotImplementedError:
            pass  # Windows doesn't support add_signal_handler

        logger.info("pipeline.starting")

        # Initialize store
        await self._store.initialize()

        # Start workers
        await self._workers.start()

        # Run fetcher and signal aggregation concurrently
        try:
            await asyncio.gather(
                self._fetcher.start(),
                self._aggregation_loop(),
                self._metrics_loop(),
            )
        except asyncio.CancelledError:
            pass
        finally:
            await self._shutdown_pipeline()

    async def _on_article_processed(self, processed: ProcessedArticle) -> None:
        """Callback invoked when a worker finishes processing an article."""
        # Save to store
        try:
            await self._store.save_processed_article(processed)
        except Exception as e:
            logger.error("pipeline.store_error", error=str(e))

        # Feed to aggregator
        await self._aggregator.ingest(processed)

    async def _aggregation_loop(self) -> None:
        """Periodically compute and store aggregated signals."""
        while not self._shutdown.is_set():
            try:
                await asyncio.wait_for(
                    self._shutdown.wait(),
                    timeout=self._signal_interval,
                )
            except asyncio.TimeoutError:
                pass

            if self._shutdown.is_set():
                break

            # Compute signals
            signals = self._aggregator.compute_signals()

            for sig in signals:
                if sig.article_count > 0:
                    await self._store.save_signal(sig)

                    logger.info(
                        "signal.computed",
                        window=f"{sig.window_minutes}min",
                        articles=sig.article_count,
                        sentiment=sig.sentiment_index,
                        momentum=sig.momentum,
                        bullish=f"{sig.bullish_ratio:.0%}",
                        bearish=f"{sig.bearish_ratio:.0%}",
                    )

    async def _metrics_loop(self) -> None:
        """Periodically log pipeline metrics."""
        while not self._shutdown.is_set():
            try:
                await asyncio.wait_for(
                    self._shutdown.wait(),
                    timeout=30,
                )
            except asyncio.TimeoutError:
                pass

            if self._shutdown.is_set():
                break

            stats = self.stats
            logger.info(
                "pipeline.metrics",
                uptime_sec=stats["uptime_seconds"],
                fetched=stats["fetcher"]["total_fetched"],
                processed=stats["workers"]["total_processed"],
                queue_depth=stats["queue_depth"],
                avg_latency_ms=stats["workers"]["avg_latency_ms"],
            )

    def _handle_shutdown(self) -> None:
        """Handle shutdown signal."""
        logger.info("pipeline.shutdown_signal")
        self._shutdown.set()
        self._fetcher.stop()

    async def _shutdown_pipeline(self) -> None:
        """Gracefully shut down all components."""
        logger.info("pipeline.shutting_down")

        self._fetcher.stop()
        await self._workers.stop()

        elapsed = time.time() - self._start_time
        logger.info(
            "pipeline.stopped",
            uptime_seconds=round(elapsed, 1),
            total_processed=self._workers.total_processed,
        )

    @property
    def stats(self) -> dict[str, Any]:
        """Return pipeline statistics."""
        return {
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "queue_depth": self._queue.qsize(),
            "queue_max_size": self._queue.maxsize,
            "fetcher": self._fetcher.stats,
            "workers": self._workers.stats,
            "aggregator": self._aggregator.stats,
        }
