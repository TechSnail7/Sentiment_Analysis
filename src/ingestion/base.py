"""
SentinelFlow — Base Source Interface.

Abstract base class and shared models for all news ingestion sources.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class RawArticle(BaseModel):
    """Unified raw article schema across all sources."""

    article_id: str = Field(description="Unique article identifier (content hash)")
    title: str = Field(description="Article headline")
    body: str = Field(default="", description="Article body/summary text")
    source: str = Field(description="Source name (reuters, newsapi, websocket)")
    source_url: str = Field(default="", description="Original article URL")
    published_at: str = Field(description="ISO-8601 publication timestamp")
    category: str = Field(default="general", description="News category")
    tickers: list[str] = Field(default_factory=list, description="Mentioned stock tickers")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Extra metadata")

    @staticmethod
    def generate_id(title: str, source: str) -> str:
        """Generate a deterministic article ID from title + source."""
        content = f"{title.strip().lower()}:{source.strip().lower()}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class BaseSource(ABC):
    """
    Abstract base class for news ingestion sources.

    All sources must implement the async `fetch()` method which yields
    RawArticle objects. Sources handle their own rate limiting,
    pagination, and error recovery.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._fetch_count: int = 0
        self._error_count: int = 0
        self._last_fetch: datetime | None = None

    @abstractmethod
    async def fetch(self) -> list[RawArticle]:
        """
        Fetch the latest articles from this source.

        Returns:
            List of RawArticle objects.
        """
        ...

    async def safe_fetch(self) -> list[RawArticle]:
        """Fetch with error handling and metrics."""
        try:
            articles = await self.fetch()
            self._fetch_count += 1
            self._last_fetch = datetime.now(timezone.utc)
            return articles
        except Exception as e:
            self._error_count += 1
            import structlog
            structlog.get_logger().error(
                "source.fetch.failed",
                source=self.name,
                error=str(e),
                error_count=self._error_count,
            )
            return []

    @property
    def stats(self) -> dict[str, Any]:
        """Return source fetch statistics."""
        return {
            "name": self.name,
            "fetch_count": self._fetch_count,
            "error_count": self._error_count,
            "last_fetch": self._last_fetch.isoformat() if self._last_fetch else None,
        }
