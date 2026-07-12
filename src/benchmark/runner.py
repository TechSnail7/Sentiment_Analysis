"""
SentinelFlow — Benchmark Runner.

Runs both sync and async pipelines on identical workloads,
measures throughput, latency, and memory, then generates
a comparison report proving the 400%+ speedup.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import psutil
import structlog
from rich.console import Console
from rich.table import Table

from src.benchmark.async_pipeline import AsyncBenchmarkResult, AsyncPipeline
from src.benchmark.sync_pipeline import SyncBenchmarkResult, SyncPipeline
from src.config import get_settings

logger = structlog.get_logger(__name__)
console = Console()


@dataclass
class BenchmarkReport:
    """Complete benchmark comparison report."""

    article_count: int
    sync_result: SyncBenchmarkResult
    async_results: list[AsyncBenchmarkResult]
    speedup_multipliers: list[float]
    peak_throughput: float
    peak_speedup: float
    peak_workers: int
    memory_usage_mb: float
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_count": self.article_count,
            "sync": asdict(self.sync_result),
            "async_runs": [asdict(r) for r in self.async_results],
            "speedup_multipliers": self.speedup_multipliers,
            "peak_throughput": self.peak_throughput,
            "peak_speedup": self.peak_speedup,
            "peak_workers": self.peak_workers,
            "memory_usage_mb": self.memory_usage_mb,
            "timestamp": self.timestamp,
        }


class BenchmarkRunner:
    """
    Runs sync vs async pipeline benchmarks and generates comparison reports.

    Proves the 400% throughput optimization claim by running identical
    workloads through both paradigms and measuring the difference.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._article_count = settings.benchmark_article_count
        self._concurrency_levels = settings.concurrency_levels

    async def run(
        self,
        article_count: int | None = None,
        mode: str = "both",
    ) -> BenchmarkReport:
        """
        Execute the full benchmark suite.

        Args:
            article_count: Override the number of articles.
            mode: 'sync', 'async', or 'both'.

        Returns:
            BenchmarkReport with comparison data.
        """
        count = article_count or self._article_count
        process = psutil.Process()

        console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
        console.print(f"[bold cyan]  SentinelFlow Benchmark Suite[/bold cyan]")
        console.print(f"[bold cyan]  Articles: {count} | Mode: {mode}[/bold cyan]")
        console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")

        # ── Sync Benchmark ──
        sync_result = SyncBenchmarkResult(
            total_articles=0, total_time_seconds=0,
            throughput_per_second=0, avg_latency_ms=0, errors=0,
        )

        if mode in ("sync", "both"):
            console.print("[yellow]> Running synchronous baseline...[/yellow]")
            sync_pipeline = SyncPipeline()
            sync_result = sync_pipeline.run(count)

            console.print(
                f"  Sync: [white]{sync_result.throughput_per_second:.1f} articles/sec[/white] "
                f"in {sync_result.total_time_seconds:.2f}s\n"
            )

        # ── Async Benchmarks ──
        async_results: list[AsyncBenchmarkResult] = []
        speedups: list[float] = []

        if mode in ("async", "both"):
            console.print("[green]> Running async pipeline at different concurrency levels...[/green]")

            for workers in self._concurrency_levels:
                console.print(f"  -> Workers: {workers}...", end=" ")

                async_pipeline = AsyncPipeline()
                result = await async_pipeline.run(count, worker_count=workers)
                async_results.append(result)

                speedup = (
                    result.throughput_per_second / sync_result.throughput_per_second
                    if sync_result.throughput_per_second > 0
                    else 0.0
                )
                speedups.append(round(speedup, 2))

                console.print(
                    f"[white]{result.throughput_per_second:.1f} articles/sec[/white] "
                    f"([green]{speedup:.1f}x[/green] speedup)"
                )

        # Memory usage
        memory_mb = process.memory_info().rss / (1024 * 1024)

        # Peak stats
        peak_throughput = max((r.throughput_per_second for r in async_results), default=0)
        peak_speedup = max(speedups, default=0)
        peak_workers = (
            async_results[speedups.index(peak_speedup)].worker_count
            if speedups else 0
        )

        report = BenchmarkReport(
            article_count=count,
            sync_result=sync_result,
            async_results=async_results,
            speedup_multipliers=speedups,
            peak_throughput=round(peak_throughput, 2),
            peak_speedup=round(peak_speedup, 2),
            peak_workers=peak_workers,
            memory_usage_mb=round(memory_mb, 1),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

        # Display results
        self._print_report(report)

        # Save to file
        self._save_report(report)

        return report

    def _print_report(self, report: BenchmarkReport) -> None:
        """Print a formatted benchmark report table."""
        console.print(f"\n[bold cyan]{'='*60}[/bold cyan]")
        console.print("[bold cyan]  BENCHMARK RESULTS[/bold cyan]")
        console.print(f"[bold cyan]{'='*60}[/bold cyan]\n")

        table = Table(title="Throughput Comparison", show_lines=True)
        table.add_column("Mode", style="bold")
        table.add_column("Workers", justify="center")
        table.add_column("Time (s)", justify="right")
        table.add_column("Throughput (art/s)", justify="right", style="cyan")
        table.add_column("Avg Latency (ms)", justify="right")
        table.add_column("Speedup", justify="right", style="green bold")
        table.add_column("Errors", justify="right")

        # Sync row
        table.add_row(
            "[yellow]Sync (Baseline)[/yellow]",
            "1",
            f"{report.sync_result.total_time_seconds:.2f}",
            f"{report.sync_result.throughput_per_second:.1f}",
            f"{report.sync_result.avg_latency_ms:.1f}",
            "1.0x",
            str(report.sync_result.errors),
        )

        # Async rows
        for result, speedup in zip(report.async_results, report.speedup_multipliers):
            is_peak = result.throughput_per_second == report.peak_throughput
            marker = " [bold green](PEAK)[/bold green]" if is_peak else ""

            table.add_row(
                f"[cyan]Async Pipeline[/cyan]{marker}",
                str(result.worker_count),
                f"{result.total_time_seconds:.2f}",
                f"{result.throughput_per_second:.1f}",
                f"{result.avg_latency_ms:.1f}",
                f"{speedup:.1f}x",
                str(result.errors),
            )

        console.print(table)

        # Summary
        console.print(f"\n[bold green]Peak Throughput: {report.peak_throughput:.1f} articles/sec[/bold green]")
        console.print(f"[bold green]Peak Speedup: {report.peak_speedup:.1f}x over sync baseline[/bold green]")
        console.print(f"[dim]Memory Usage: {report.memory_usage_mb:.1f} MB[/dim]\n")

        if report.peak_speedup >= 4.0:
            console.print("[bold green]BENCHMARK PASSED: Achieved >=4x throughput optimization![/bold green]\n")
        else:
            console.print("[bold yellow]Speedup below 4x target -- consider increasing worker count or article volume[/bold yellow]\n")

    @staticmethod
    def _save_report(report: BenchmarkReport) -> None:
        """Save benchmark report to JSON."""
        output_dir = Path("benchmark_results")
        output_dir.mkdir(exist_ok=True)

        output_file = output_dir / f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, "w") as f:
            json.dump(report.to_dict(), f, indent=2)

        console.print(f"[dim]Report saved to {output_file}[/dim]")
