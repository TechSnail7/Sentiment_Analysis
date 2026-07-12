"""
SentinelFlow — Async Fetcher Pool.

Orchestrates all ingestion sources concurrently, pushing raw articles
into a bounded asyncio.Queue with backpressure.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from src.config import get_settings
from src.ingestion.base import BaseSource, RawArticle
from src.ingestion.newsapi_source import NewsAPISource
from src.ingestion.rss_source import RSSSource
from src.ingestion.websocket_source import WebSocketSource

logger = structlog.get_logger(__name__)


class AsyncFetcherPool:
    """
    Concurrent source fetcher with backpressure.

    Manages multiple news sources, runs them concurrently via
    asyncio.TaskGroup, and pushes articles into a bounded queue.
    The bounded queue provides natural backpressure — if workers
    fall behind, producers automatically slow down.
    """

    def __init__(
        self,
        queue: asyncio.Queue[RawArticle | None],
        sources: list[BaseSource] | None = None,
    ) -> None:
        settings = get_settings()
        self._queue = queue
        self._fetch_interval = settings.fetch_interval_seconds
        self._shutdown = asyncio.Event()
        self._total_fetched: int = 0
        self._cycle_count: int = 0

        # Default sources
        self._sources: list[BaseSource] = sources or [
            RSSSource(),
            NewsAPISource(),
            WebSocketSource(simulated=True),
        ]

    async def start(self) -> None:
        """
        Start the continuous fetch loop.

        Runs until shutdown is signaled. Each cycle fetches from all
        sources concurrently, then waits for the configured interval.
        """
        logger.info(
            "fetcher.started",
            sources=len(self._sources),
            interval=self._fetch_interval,
            queue_maxsize=self._queue.maxsize,
        )

        while not self._shutdown.is_set():
            await self._fetch_cycle()
            self._cycle_count += 1

            # Wait for interval or shutdown
            try:
                await asyncio.wait_for(
                    self._shutdown.wait(),
                    timeout=self._fetch_interval,
                )
            except asyncio.TimeoutError:
                pass  # Normal — interval elapsed, loop continues

        logger.info(
            "fetcher.stopped",
            total_fetched=self._total_fetched,
            cycles=self._cycle_count,
        )

    async def _fetch_cycle(self) -> None:
        """Execute one fetch cycle across all sources concurrently."""
        cycle_count = 0

        # Fetch from all sources concurrently
        tasks = [source.safe_fetch() for source in self._sources]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                logger.error("fetcher.source_error", error=str(result))
                continue

            if isinstance(result, list):
                for article in result:
                    try:
                        # put_nowait raises QueueFull if bounded queue is full
                        # In that case, use blocking put (backpressure)
                        await asyncio.wait_for(
                            self._queue.put(article),
                            timeout=5.0,
                        )
                        cycle_count += 1
                    except asyncio.TimeoutError:
                        logger.warning(
                            "fetcher.queue_full",
                            dropped_article=article.article_id,
                        )

        self._total_fetched += cycle_count
        logger.info(
            "fetcher.cycle_complete",
            cycle=self._cycle_count + 1,
            articles=cycle_count,
            queue_size=self._queue.qsize(),
        )

    async def run_once(self) -> int:
        """Run a single fetch cycle (useful for benchmarks)."""
        await self._fetch_cycle()
        return self._total_fetched

    def stop(self) -> None:
        """Signal the fetcher to stop after the current cycle."""
        self._shutdown.set()

    @property
    def stats(self) -> dict[str, Any]:
        """Return fetcher pool statistics."""
        return {
            "total_fetched": self._total_fetched,
            "cycles": self._cycle_count,
            "queue_size": self._queue.qsize(),
            "queue_maxsize": self._queue.maxsize,
            "sources": [s.stats for s in self._sources],
        }
