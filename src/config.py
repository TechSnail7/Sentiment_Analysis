"""
SentinelFlow — Centralized Configuration.

All pipeline settings loaded from environment variables / .env file,
validated via Pydantic Settings.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Pipeline-wide configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── News Sources ──
    newsapi_key: str = Field(
        default="demo",
        description="NewsAPI.org API key",
    )
    rss_feeds: str = Field(
        default=(
            "https://feeds.reuters.com/reuters/businessNews,"
            "https://feeds.reuters.com/reuters/topNews,"
            "https://feeds.bbci.co.uk/news/business/rss.xml"
        ),
        description="Comma-separated RSS feed URLs",
    )
    websocket_url: str = Field(
        default="wss://stream.example.com/news",
        description="WebSocket news stream URL",
    )

    # ── Pipeline ──
    queue_max_size: int = Field(
        default=500,
        ge=10,
        description="Bounded queue size for backpressure",
    )
    worker_count: int = Field(
        default=8,
        ge=1,
        le=64,
        description="Number of async sentiment workers",
    )
    fetch_interval_seconds: int = Field(
        default=30,
        ge=5,
        description="Seconds between fetch cycles",
    )
    max_concurrent_fetches: int = Field(
        default=10,
        ge=1,
        description="Max concurrent HTTP fetches",
    )

    # ── Sentiment Model ──
    sentiment_model: str = Field(
        default="vader",
        description="Sentiment model: 'vader' (lightweight) or 'finbert' (accurate)",
    )
    finbert_model_name: str = Field(
        default="ProsusAI/finbert",
        description="HuggingFace model ID for FinBERT",
    )

    # ── Storage ──
    database_path: str = Field(
        default="data/sentinelflow.db",
        description="SQLite database path",
    )

    # ── API ──
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    # ── Logging ──
    log_level: str = Field(default="INFO")

    # ── Benchmark ──
    benchmark_article_count: int = Field(
        default=200,
        description="Number of synthetic articles for benchmarking",
    )
    benchmark_concurrency_levels: str = Field(
        default="1,4,8,16,32",
        description="Comma-separated concurrency levels to benchmark",
    )

    @property
    def rss_feed_list(self) -> list[str]:
        """Parse comma-separated RSS feeds into a list."""
        return [url.strip() for url in self.rss_feeds.split(",") if url.strip()]

    @property
    def concurrency_levels(self) -> list[int]:
        """Parse comma-separated concurrency levels."""
        return [int(x.strip()) for x in self.benchmark_concurrency_levels.split(",")]

    @property
    def db_path(self) -> Path:
        """Return the database path as a Path object."""
        p = Path(self.database_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
