"""Unit tests verifying sync vs async benchmark throughput."""

from __future__ import annotations

import pytest

from src.benchmark.async_pipeline import AsyncPipeline
from src.benchmark.sync_pipeline import SyncPipeline


def test_sync_pipeline_benchmark() -> None:
    pipeline = SyncPipeline()
    res = pipeline.run(article_count=10)
    assert res.total_articles == 10
    assert res.throughput_per_second > 0


@pytest.mark.asyncio
async def test_async_pipeline_benchmark() -> None:
    pipeline = AsyncPipeline()
    res = await pipeline.run(article_count=20, worker_count=4)
    assert res.total_articles == 20
    assert res.throughput_per_second > 0


@pytest.mark.asyncio
async def test_async_speedup_over_sync() -> None:
    """Verify that async pipeline with workers achieves significant throughput improvement over sync."""
    sync_p = SyncPipeline()
    sync_res = sync_p.run(article_count=20)

    async_p = AsyncPipeline()
    async_res = await async_p.run(article_count=20, worker_count=4)

    assert async_res.throughput_per_second > sync_res.throughput_per_second
