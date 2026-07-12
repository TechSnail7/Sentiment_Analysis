"""
SentinelFlow — NewsAPI Source.

Async client for NewsAPI.org with category filtering,
rate-limit awareness, and exponential backoff.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import aiohttp
import structlog

from src.config import get_settings
from src.ingestion.base import BaseSource, RawArticle

logger = structlog.get_logger(__name__)

NEWSAPI_BASE = "https://newsapi.org/v2"


class NewsAPISource(BaseSource):
    """
    Async NewsAPI.org headline fetcher.

    Queries the /top-headlines and /everything endpoints
    for business and financial news.
    """

    def __init__(self, api_key: str | None = None) -> None:
        super().__init__(name="newsapi")
        settings = get_settings()
        self._api_key = api_key or settings.newsapi_key
        self._seen_ids: set[str] = set()
        self._backoff_seconds: float = 1.0
        self._max_backoff: float = 60.0

    async def fetch(self) -> list[RawArticle]:
        """
        Fetch latest financial headlines from NewsAPI.

        Queries multiple categories concurrently.
        """
        queries = [
            {"category": "business", "country": "us"},
            {"q": "stock market OR economy OR federal reserve OR inflation", "language": "en"},
            {"q": "earnings OR IPO OR merger OR acquisition", "language": "en"},
        ]

        all_articles: list[RawArticle] = []

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=20),
        ) as session:
            for query_params in queries:
                try:
                    articles = await self._query(session, query_params)
                    all_articles.extend(articles)
                    self._backoff_seconds = 1.0  # Reset on success
                except aiohttp.ClientResponseError as e:
                    if e.status == 429:
                        logger.warning(
                            "newsapi.rate_limited",
                            backoff=self._backoff_seconds,
                        )
                        await asyncio.sleep(self._backoff_seconds)
                        self._backoff_seconds = min(
                            self._backoff_seconds * 2, self._max_backoff
                        )
                    else:
                        logger.warning("newsapi.error", status=e.status, error=str(e))
                except Exception as e:
                    logger.warning("newsapi.fetch_error", error=str(e))

        # Deduplicate
        unique = [a for a in all_articles if a.article_id not in self._seen_ids]
        for a in unique:
            self._seen_ids.add(a.article_id)

        logger.info(
            "newsapi.fetched",
            raw_count=len(all_articles),
            unique_count=len(unique),
        )

        return unique

    async def _query(
        self,
        session: aiohttp.ClientSession,
        params: dict[str, str],
    ) -> list[RawArticle]:
        """Execute a single NewsAPI query."""
        endpoint = (
            f"{NEWSAPI_BASE}/top-headlines"
            if "category" in params
            else f"{NEWSAPI_BASE}/everything"
        )

        query_params = {**params, "apiKey": self._api_key, "pageSize": "50"}

        async with session.get(endpoint, params=query_params) as response:
            response.raise_for_status()
            data = await response.json()

        articles: list[RawArticle] = []

        for item in data.get("articles", []):
            title = (item.get("title") or "").strip()
            if not title or title == "[Removed]":
                continue

            source_name = item.get("source", {}).get("name", "unknown")
            pub_at = item.get("publishedAt", datetime.now(timezone.utc).isoformat())

            article_id = RawArticle.generate_id(title, f"newsapi:{source_name}")

            articles.append(RawArticle(
                article_id=article_id,
                title=title,
                body=(item.get("description") or "").strip(),
                source=f"newsapi:{source_name}",
                source_url=item.get("url", ""),
                published_at=pub_at,
                category="business",
                metadata={
                    "author": item.get("author", ""),
                    "image_url": item.get("urlToImage", ""),
                },
            ))

        return articles
