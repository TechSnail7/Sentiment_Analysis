"""
SentinelFlow — RSS Feed Source.

Async RSS/Atom feed fetcher using aiohttp + feedparser.
Supports multiple financial news feeds with deduplication.
"""

from __future__ import annotations

from datetime import datetime, timezone
from time import mktime
from typing import Any

import aiohttp
import feedparser
import structlog

from src.config import get_settings
from src.ingestion.base import BaseSource, RawArticle

logger = structlog.get_logger(__name__)


class RSSSource(BaseSource):
    """
    Asynchronous RSS/Atom feed ingestion source.

    Fetches multiple RSS feeds concurrently, parses entries,
    and deduplicates by content hash.
    """

    def __init__(self, feed_urls: list[str] | None = None) -> None:
        super().__init__(name="rss")
        settings = get_settings()
        self._feed_urls = feed_urls or settings.rss_feed_list
        self._seen_ids: set[str] = set()
        self._max_seen = 10000  # Cap memory usage

    async def fetch(self) -> list[RawArticle]:
        """
        Fetch articles from all configured RSS feeds concurrently.

        Returns:
            Deduplicated list of RawArticle objects.
        """
        all_articles: list[RawArticle] = []

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=15),
            headers={"User-Agent": "SentinelFlow/1.0"},
        ) as session:
            for url in self._feed_urls:
                try:
                    articles = await self._fetch_feed(session, url)
                    all_articles.extend(articles)
                except Exception as e:
                    logger.warning("rss.feed.error", url=url, error=str(e))

        # Deduplicate
        unique = self._deduplicate(all_articles)

        logger.info(
            "rss.fetched",
            feeds=len(self._feed_urls),
            raw_count=len(all_articles),
            unique_count=len(unique),
        )

        return unique

    async def _fetch_feed(
        self,
        session: aiohttp.ClientSession,
        url: str,
    ) -> list[RawArticle]:
        """Fetch and parse a single RSS feed."""
        async with session.get(url) as response:
            if response.status != 200:
                logger.warning("rss.http_error", url=url, status=response.status)
                return []

            content = await response.text()

        feed = feedparser.parse(content)
        articles: list[RawArticle] = []

        for entry in feed.entries:
            title = entry.get("title", "").strip()
            if not title:
                continue

            # Extract publication time
            pub_time = self._parse_pub_date(entry)

            # Extract body/summary
            body = ""
            if hasattr(entry, "summary"):
                body = entry.summary
            elif hasattr(entry, "description"):
                body = entry.description

            article_id = RawArticle.generate_id(title, f"rss:{url[:50]}")

            articles.append(RawArticle(
                article_id=article_id,
                title=title,
                body=body,
                source=f"rss:{self._extract_domain(url)}",
                source_url=entry.get("link", ""),
                published_at=pub_time,
                category=self._classify_category(entry),
                metadata={
                    "feed_url": url,
                    "author": entry.get("author", ""),
                },
            ))

        return articles

    def _deduplicate(self, articles: list[RawArticle]) -> list[RawArticle]:
        """Remove duplicate articles by ID."""
        unique: list[RawArticle] = []
        for article in articles:
            if article.article_id not in self._seen_ids:
                self._seen_ids.add(article.article_id)
                unique.append(article)

        # Cap seen IDs to prevent unbounded memory growth
        if len(self._seen_ids) > self._max_seen:
            excess = len(self._seen_ids) - self._max_seen
            # Remove oldest (arbitrary since set is unordered, but prevents growth)
            for _ in range(excess):
                self._seen_ids.pop()

        return unique

    @staticmethod
    def _parse_pub_date(entry: Any) -> str:
        """Extract and normalize publication date from a feed entry."""
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            try:
                dt = datetime.fromtimestamp(mktime(entry.published_parsed), tz=timezone.utc)
                return dt.isoformat()
            except (ValueError, OverflowError):
                pass

        if hasattr(entry, "updated_parsed") and entry.updated_parsed:
            try:
                dt = datetime.fromtimestamp(mktime(entry.updated_parsed), tz=timezone.utc)
                return dt.isoformat()
            except (ValueError, OverflowError):
                pass

        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _extract_domain(url: str) -> str:
        """Extract domain name from a URL."""
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            domain = parsed.netloc.replace("www.", "")
            return domain.split(".")[0] if domain else "unknown"
        except Exception:
            return "unknown"

    @staticmethod
    def _classify_category(entry: Any) -> str:
        """Classify article category from feed entry tags."""
        if hasattr(entry, "tags"):
            for tag in entry.tags:
                term = tag.get("term", "").lower()
                if any(k in term for k in ("business", "market", "econom", "financ")):
                    return "business"
                if any(k in term for k in ("tech", "crypto", "blockchain")):
                    return "technology"
        return "general"
