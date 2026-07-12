"""
SentinelFlow — CLI Entrypoint.

Commands: run (pipeline), serve (API), bench (benchmark).
"""

from __future__ import annotations

import asyncio

import click
import structlog
import uvicorn


@click.group()
def main() -> None:
    """SentinelFlow — Async Financial Sentiment Pipeline."""
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.dev.ConsoleRenderer(colors=True),
        ],
    )


@main.command()
def run() -> None:
    """Run the full ingestion pipeline."""
    from src.pipeline import SentinelPipeline

    click.echo("Starting SentinelFlow pipeline...")
    pipeline = SentinelPipeline()
    try:
        asyncio.run(pipeline.run())
    except KeyboardInterrupt:
        click.echo("\nPipeline stopped.")


@main.command()
@click.option("--host", default="0.0.0.0", help="API host")
@click.option("--port", default=8000, help="API port")
def serve(host: str, port: int) -> None:
    """Start the FastAPI server."""
    click.echo(f"Starting API server on {host}:{port}")
    uvicorn.run(
        "src.api.server:app",
        host=host,
        port=port,
        reload=True,
    )


@main.command()
@click.option("--articles", default=200, help="Number of articles to benchmark")
@click.option("--mode", default="both", type=click.Choice(["sync", "async", "both"]))
def bench(articles: int, mode: str) -> None:
    """Run the sync vs async benchmark suite."""
    from src.benchmark.runner import BenchmarkRunner

    click.echo("Starting benchmark suite...")
    runner = BenchmarkRunner()
    asyncio.run(runner.run(article_count=articles, mode=mode))


if __name__ == "__main__":
    main()
